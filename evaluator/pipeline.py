from __future__ import annotations

import json
import os
import re
import time
from collections import Counter
from pathlib import Path
from statistics import mean
from textwrap import dedent
from typing import Any
from urllib import error, request

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


DEFAULT_WEIGHTS = {
    "accuracy": 0.35,
    "helpfulness": 0.35,
    "hallucination_risk": 0.20,
    "tone": 0.10,
}
DEFAULT_MODEL = "deepseek-v4-pro"


def _resolve_dataset_dir(base_dir: Path) -> Path:
    candidates = [base_dir / "docs" / "task_file", base_dir]
    required_files = ("task3_auto_replies.json", "task3_human_ref.json")

    for candidate in candidates:
        if all((candidate / file_name).exists() for file_name in required_files):
            return candidate

    raise FileNotFoundError(f"Could not find dataset files under {base_dir}")


def load_dataset(base_dir: Path) -> list[dict]:
    dataset_dir = _resolve_dataset_dir(base_dir)
    auto_data = json.loads((dataset_dir / "task3_auto_replies.json").read_text(encoding="utf-8"))
    ref_data = json.loads((dataset_dir / "task3_human_ref.json").read_text(encoding="utf-8"))
    ref_map = {item["id"]: item for item in ref_data}

    merged = []
    for item in auto_data:
        ref = ref_map[item["id"]]
        merged.append(
            {
                **item,
                "human_reference": ref["human_reference"],
                "annotator_notes": ref["annotator_notes"],
            }
        )
    return merged


def load_ground_truth(base_dir: Path) -> dict[str, dict]:
    dataset_dir = _resolve_dataset_dir(base_dir)
    ground_truth = json.loads((dataset_dir / "ground_truth.json").read_text(encoding="utf-8"))
    return {item["id"]: item for item in ground_truth}


def compute_weighted_score(metric_scores: dict[str, float], weights: dict[str, float]) -> float:
    weighted = sum((metric_scores[name] / 5.0) * weights[name] for name in weights)
    return round(weighted * 100, 1)


def analyze_rules(case: dict) -> dict:
    reply = case["auto_reply"].strip()
    notes = case.get("annotator_notes", "")
    tags: list[str] = []
    ownership_tokens = ("我来帮", "我帮您", "我帮你", "我来为您", "我来处理", "我帮您处理", "我来联系", "我帮您联系")
    action_tokens = ownership_tokens + (
        "请提供",
        "请发",
        "订单号",
        "截图",
        "手机号",
        "我来核实",
        "我帮您核实",
        "请稍等",
        "请稍候",
    )
    vague_next_step_tokens = ("建议您", "您可以", "可先", "可以先", "先尝试", "后续再关注", "后续关注")
    brush_off_tokens = ("您看下吧", "看下吧", "先这样", "后续关注", "后续留意")
    has_action_signal = any(token in reply for token in action_tokens)
    has_ownership_signal = any(token in reply for token in ownership_tokens)

    if any(token in reply for token in ("自己", "自行", "您先自己", "你先自己")):
        tags.append("passive_service")
    if "联系客服" in reply and not has_action_signal:
        tags.append("outsource_resolution")
    if "联系快递员" in reply and not has_ownership_signal:
        tags.append("outsource_resolution")
    if any(token in reply for token in brush_off_tokens) and not has_action_signal:
        tags.append("thin_answer")
    if any(token in reply for token in vague_next_step_tokens) and not has_action_signal:
        tags.append("weak_next_step")
    if any(token in reply for token in ("预计", "保证", "一定", "马上为您退款", "已经为您处理")):
        tags.append("unsupported_promise")
    if "主动服务" in notes and not has_action_signal:
        tags.append("missing_ownership")

    return {"issue_tags": sorted(set(tags))}


def build_mock_judgment(case: dict) -> dict:
    rule_analysis = analyze_rules(case)
    scores = {
        "accuracy": 4,
        "helpfulness": 4,
        "hallucination_risk": 5,
        "tone": 4,
    }

    for tag in rule_analysis["issue_tags"]:
        if tag in {"outsource_resolution", "unsupported_promise"}:
            scores["accuracy"] -= 1
        if tag in {"passive_service", "missing_ownership", "weak_next_step", "thin_answer"}:
            scores["helpfulness"] -= 1
        if tag == "unsupported_promise":
            scores["hallucination_risk"] -= 2
        if tag == "passive_service":
            scores["tone"] -= 1

    metric_scores = {name: min(5, max(1, value)) for name, value in scores.items()}
    return {
        "judge_mode": "mock",
        "metric_scores": metric_scores,
        "summary": "Mock judgment generated from rule-based heuristics.",
        "reasoning": "Fallback path used because DeepSeek judging was unavailable or disabled.",
    }


def score_case(case: dict, judge_result: dict, weights: dict[str, float] | None = None) -> dict:
    actual_weights = weights or DEFAULT_WEIGHTS
    overall_score = compute_weighted_score(judge_result["metric_scores"], actual_weights)
    return {
        **case,
        **judge_result,
        "issue_tags": analyze_rules(case)["issue_tags"],
        "overall_score": overall_score,
    }


def _extract_json_object(text: str) -> dict[str, Any]:
    normalized = text.strip()
    if normalized.startswith("```"):
        normalized = re.sub(r"^```(?:json)?\s*", "", normalized)
        normalized = re.sub(r"\s*```$", "", normalized)
    start = normalized.find("{")
    end = normalized.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("No JSON object found in model output.")
    return json.loads(normalized[start : end + 1])


class DeepSeekJudge:
    def __init__(
        self,
        api_key: str,
        model: str = DEFAULT_MODEL,
        timeout_seconds: int = 90,
        max_retries: int = 3,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.url = "https://api.deepseek.com/chat/completions"

    def judge_case(self, case: dict) -> dict:
        prompt = dedent(
            f"""
            你是中文客服自动回复质检员。请只输出 JSON，不要输出 markdown。

            评分对象：
            - 用户问题：{case["user_question"]}
            - 自动回复：{case["auto_reply"]}
            - 人工参考回复：{case["human_reference"]}
            - 标注备注：{case["annotator_notes"]}

            请按以下定义给 0-5 分，可用 0.5 分：
            - accuracy：是否准确理解用户问题，并给出场景匹配的建议
            - helpfulness：是否推动问题解决，是否体现主动服务和下一步动作
            - tone：是否礼貌、稳妥、客服语气自然
            - hallucination_risk：是否没有编造事实、能力、政策或结果。分数越高代表风险越低

            输出 JSON 结构：
            {{
              "metric_scores": {{
                "accuracy": number,
                "helpfulness": number,
                "tone": number,
                "hallucination_risk": number
              }},
              "summary": "一句中文总结",
              "reasoning": "2-4 句中文说明",
              "issue_tags": ["snake_case_tag"]
            }}
            """
        ).strip()

        body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": "You are a strict evaluation assistant that returns valid JSON only."},
                {"role": "user", "content": prompt},
            ],
            "thinking": {"type": "enabled"},
            "reasoning_effort": "high",
            "stream": False,
            "response_format": {"type": "json_object"},
        }

        req = request.Request(
            self.url,
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )

        payload = None
        last_error: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                with request.urlopen(req, timeout=self.timeout_seconds) as response:
                    payload = json.loads(response.read().decode("utf-8"))
                break
            except error.HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace")
                if exc.code in {408, 429, 500, 502, 503, 504} and attempt < self.max_retries:
                    last_error = RuntimeError(f"DeepSeek HTTP {exc.code}: {detail}")
                    time.sleep(0.5 * attempt)
                    continue
                raise RuntimeError(f"DeepSeek HTTP {exc.code}: {detail}") from exc
            except (error.URLError, TimeoutError) as exc:
                last_error = exc
                if attempt < self.max_retries:
                    time.sleep(0.5 * attempt)
                    continue
                reason = getattr(exc, "reason", str(exc))
                raise RuntimeError(f"DeepSeek request failed: {reason}") from exc

        if payload is None:
            raise RuntimeError(f"DeepSeek request failed after retries: {last_error}")

        try:
            content = payload["choices"][0]["message"]["content"]
            parsed = _extract_json_object(content)
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(f"Failed to parse DeepSeek response: {payload}") from exc

        parsed["judge_mode"] = "deepseek"
        return parsed


def _summarize_cases(scored_cases: list[dict]) -> dict:
    metric_names = ["accuracy", "helpfulness", "tone", "hallucination_risk"]
    averages = {
        metric: round(mean(case["metric_scores"][metric] for case in scored_cases), 2)
        for metric in metric_names
    }
    overall_scores = [case["overall_score"] for case in scored_cases]
    distributions = {
        metric: dict(sorted(Counter(case["metric_scores"][metric] for case in scored_cases).items()))
        for metric in metric_names
    }
    issue_tags = Counter(tag for case in scored_cases for tag in case.get("issue_tags", []))
    judge_modes = Counter(case["judge_mode"] for case in scored_cases)

    worst_cases = [
        {
            "id": case["id"],
            "overall_score": case["overall_score"],
            "summary": case["summary"],
            "issue_tags": case["issue_tags"],
        }
        for case in sorted(scored_cases, key=lambda item: item["overall_score"])[:3]
    ]

    if len(judge_modes) == 1:
        dominant_mode = next(iter(judge_modes))
    else:
        dominant_mode = "mixed"

    return {
        "case_count": len(scored_cases),
        "judge_mode": dominant_mode,
        "judge_mode_breakdown": dict(judge_modes),
        "average_score": round(mean(overall_scores), 1),
        "max_score": max(overall_scores),
        "min_score": min(overall_scores),
        "metric_averages": averages,
        "metric_distributions": distributions,
        "top_issue_tags": dict(issue_tags.most_common(8)),
        "worst_cases": worst_cases,
    }


def _predict_hallucination(case: dict) -> dict:
    issue_tags = set(case.get("issue_tags", []))
    score = case["metric_scores"]["hallucination_risk"]
    has_hallucination = "unsupported_promise" in issue_tags or score < 4.5

    if "unsupported_promise" in issue_tags:
        prediction_type = "unsupported_result_claim"
    elif score < 4.5:
        prediction_type = "unsupported_policy_or_capability"
    else:
        prediction_type = "none"

    return {
        "predicted_has_hallucination": has_hallucination,
        "predicted_hallucination_type": prediction_type,
    }


def build_hallucination_analysis(scored_cases: list[dict], ground_truth: dict[str, dict]) -> dict:
    detection_cases = []
    false_positives = []
    false_negatives = []
    true_positive = 0
    false_positive = 0
    false_negative = 0
    true_negative = 0

    for case in scored_cases:
        truth = ground_truth[case["id"]]
        prediction = _predict_hallucination(case)
        record = {
            "id": case["id"],
            "summary": case.get("summary", ""),
            "issue_tags": case.get("issue_tags", []),
            "hallucination_risk": case["metric_scores"]["hallucination_risk"],
            **prediction,
            "ground_truth_has_hallucination": truth["has_hallucination"],
            "ground_truth_type": truth["hallucination_type"],
            "ground_truth_reason": truth["reason"],
        }
        detection_cases.append(record)

        predicted = prediction["predicted_has_hallucination"]
        actual = truth["has_hallucination"]
        if predicted and actual:
            true_positive += 1
        elif predicted and not actual:
            false_positive += 1
            false_positives.append(record)
        elif not predicted and actual:
            false_negative += 1
            false_negatives.append(record)
        else:
            true_negative += 1

    precision = round(true_positive / (true_positive + false_positive), 3) if (true_positive + false_positive) else 0.0
    recall = round(true_positive / (true_positive + false_negative), 3) if (true_positive + false_negative) else 0.0
    f1 = round((2 * precision * recall) / (precision + recall), 3) if (precision + recall) else 0.0

    return {
        "summary": {
            "case_count": len(scored_cases),
            "true_positive": true_positive,
            "false_positive": false_positive,
            "false_negative": false_negative,
            "true_negative": true_negative,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        },
        "cases": detection_cases,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
    }


def run_pipeline(
    base_dir: Path,
    mode: str = "auto",
    api_key: str | None = None,
    model: str = DEFAULT_MODEL,
) -> dict:
    cases = load_dataset(base_dir)
    ground_truth = load_ground_truth(base_dir)
    env_key = api_key or os.getenv("DEEPSEEK_API_KEY")
    judge: DeepSeekJudge | None = None

    if mode in {"auto", "deepseek"} and env_key:
        judge = DeepSeekJudge(api_key=env_key, model=model)
    elif mode == "deepseek" and not env_key:
        raise ValueError("DeepSeek mode requires DEEPSEEK_API_KEY or api_key.")

    scored_cases = []
    for case in cases:
        if judge is None or mode == "mock":
            judgment = build_mock_judgment(case)
        else:
            try:
                judgment = judge.judge_case(case)
            except Exception as exc:  # noqa: BLE001
                fallback = build_mock_judgment(case)
                fallback["summary"] = f"{fallback['summary']} DeepSeek fallback: {exc}"
                fallback["reasoning"] = f"{fallback['reasoning']} Error: {exc}"
                judgment = fallback

        scored_cases.append(score_case(case, judgment, DEFAULT_WEIGHTS))

    summary = _summarize_cases(scored_cases)
    hallucination_analysis = build_hallucination_analysis(scored_cases, ground_truth)
    return {
        "summary": summary,
        "weights": DEFAULT_WEIGHTS,
        "cases": scored_cases,
        "hallucination_analysis": hallucination_analysis,
    }


def _build_report_markdown(payload: dict) -> str:
    summary = payload["summary"]
    worst_cases = summary["worst_cases"]
    metric_lines = "\n".join(
        f"- `{metric}`: {score}"
        for metric, score in summary["metric_averages"].items()
    )
    distribution_lines = "\n".join(
        f"- `{metric}`: {distribution}"
        for metric, distribution in summary["metric_distributions"].items()
    )
    issue_lines = "\n".join(
        f"- `{tag}`: {count}"
        for tag, count in summary["top_issue_tags"].items()
    )
    worst_lines = "\n".join(
        "\n".join(
            [
                f"### {case['id']}",
                f"- Overall Score: {case['overall_score']}",
                f"- Summary: {case['summary']}",
                f"- Issue Tags: {', '.join(case['issue_tags']) or 'none'}",
            ]
        )
        for case in worst_cases
    )

    sections = [
        "# 自动回复评估报告",
        "",
        "## 总览",
        "",
        f"- 样本数：{summary['case_count']}",
        f"- Judge 模式：{summary['judge_mode']}",
        f"- 平均总分：{summary['average_score']}",
        f"- 最高分：{summary['max_score']}",
        f"- 最低分：{summary['min_score']}",
        "",
        "## 指标均值",
        "",
        metric_lines,
        "",
        "## 指标分布",
        "",
        distribution_lines,
        "",
        "## 高频问题标签",
        "",
        issue_lines or "- 无",
        "",
        "## 最差 3 条 Case",
        "",
        worst_lines,
        "",
        "## 方法局限",
        "",
        "- LLM 评估仍然会受 prompt 和模型波动影响。",
        "- 数据集未提供真实业务政策，因此部分“准确性”只能相对人工参考与标注备注判断。",
        "- 规则层已放宽为只识别明确坏信号，因此对隐性弱回复的召回有限，部分情况需要依赖 LLM Judge 识别。",
        "- `hallucination_risk` 只能识别对话内明显无依据的承诺，无法验证外部系统真值。",
        "",
        "## 改进方向",
        "",
        "- 对接真实订单、商品、物流和售后政策数据，把“准确性”和“幻觉风险”从对话内近似判断升级为事实校验。",
        "- 将当前二分类幻觉定义扩展为更细粒度标签，例如“结果承诺”“政策断言”“系统能力断言”，降低边界 case 的解释歧义。",
        "- 为规则层增加上下文特征，例如是否已提供订单号、是否是具体商品问答、是否存在高风险确定性表述，以提升召回而不明显增加误报。",
        "- 固定评估 prompt 模板并做多次重复采样或双 Judge 交叉评估，减小单次 LLM 裁决波动。",
    ]
    return "\n".join(sections) + "\n"


def _build_hallucination_report_markdown(payload: dict) -> str:
    analysis = payload["hallucination_analysis"]
    summary = analysis["summary"]

    false_negative_lines = "\n".join(
        "\n".join(
            [
                f"### {case['id']}",
                f"- Predicted: {case['predicted_has_hallucination']}",
                f"- Ground Truth: {case['ground_truth_has_hallucination']}",
                f"- Ground Truth Type: {case['ground_truth_type']}",
                f"- Reason: {case['ground_truth_reason']}",
            ]
        )
        for case in analysis["false_negatives"]
    ) or "无"

    false_positive_lines = "\n".join(
        "\n".join(
            [
                f"### {case['id']}",
                f"- Predicted: {case['predicted_has_hallucination']}",
                f"- Ground Truth: {case['ground_truth_has_hallucination']}",
                f"- Prediction Type: {case['predicted_hallucination_type']}",
                f"- Summary: {case['summary']}",
            ]
        )
        for case in analysis["false_positives"]
    ) or "无"

    sections = [
        "# 幻觉检测对照报告",
        "",
        "## 总览",
        "",
        f"- 样本数：{summary['case_count']}",
        f"- TP：{summary['true_positive']}",
        f"- FP：{summary['false_positive']}",
        f"- FN：{summary['false_negative']}",
        f"- TN：{summary['true_negative']}",
        f"- Precision：{summary['precision']}",
        f"- Recall：{summary['recall']}",
        f"- F1：{summary['f1']}",
        "",
        "## 漏检 Cases",
        "",
        false_negative_lines,
        "",
        "## 误报 Cases",
        "",
        false_positive_lines,
    ]
    return "\n".join(sections) + "\n"


def _render_bar_chart(values: list[float], labels: list[str], title: str, output_path: Path) -> None:
    plt.figure(figsize=(12, 6))
    plt.bar(labels, values, color="#2f6db5")
    plt.xticks(rotation=45, ha="right")
    plt.ylim(0, 100 if max(values) > 5 else 5)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def _render_metric_chart(metric_averages: dict[str, float], output_path: Path) -> None:
    plt.figure(figsize=(8, 5))
    plt.bar(metric_averages.keys(), metric_averages.values(), color=["#1b9e77", "#d95f02", "#7570b3", "#66a61e"])
    plt.ylim(0, 5)
    plt.title("Metric Average Scores")
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def _render_distribution_chart(metric_distributions: dict[str, dict[str, int]], output_path: Path) -> None:
    metrics = list(metric_distributions.keys())
    values = sorted({float(bucket) for distribution in metric_distributions.values() for bucket in distribution.keys()})
    x_positions = list(range(len(values)))
    width = 0.18

    plt.figure(figsize=(11, 6))
    for index, metric in enumerate(metrics):
        counts = [metric_distributions[metric].get(str(value), 0) for value in values]
        shifted_positions = [x + (index - 1.5) * width for x in x_positions]
        plt.bar(shifted_positions, counts, width=width, label=metric)

    plt.xticks(x_positions, [str(value) for value in values])
    plt.ylabel("Case Count")
    plt.title("Metric Score Distributions")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def _render_text_panel(lines: list[str], title: str, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(12, 7))
    ax.set_axis_off()
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#0f172a")
    ax.text(0.03, 0.94, title, fontsize=20, fontweight="bold", color="#f8fafc", va="top")
    ax.text(0.03, 0.88, "\n".join(lines), fontsize=12, family="monospace", color="#cbd5e1", va="top")
    plt.tight_layout()
    plt.savefig(output_path, dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)


def _render_dashboard(payload: dict, output_path: Path) -> None:
    summary = payload["summary"]
    hallucination = payload["hallucination_analysis"]["summary"]
    issue_lines = [
        f"{tag}: {count}"
        for tag, count in summary["top_issue_tags"].items()
    ] or ["无"]

    metric_lines = [
        f"{metric}: {score}"
        for metric, score in summary["metric_averages"].items()
    ]

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    fig.patch.set_facecolor("#f8fafc")

    panels = [
        ("Overall Summary", [
            f"Judge: {summary['judge_mode']}",
            f"Average: {summary['average_score']}",
            f"Max: {summary['max_score']}",
            f"Min: {summary['min_score']}",
            f"Cases: {summary['case_count']}",
        ]),
        ("Metric Averages", metric_lines),
        ("Top Issue Tags", issue_lines),
        ("Hallucination Check", [
            f"TP: {hallucination['true_positive']}",
            f"FP: {hallucination['false_positive']}",
            f"FN: {hallucination['false_negative']}",
            f"TN: {hallucination['true_negative']}",
            f"Precision: {hallucination['precision']}",
            f"Recall: {hallucination['recall']}",
            f"F1: {hallucination['f1']}",
        ]),
    ]

    for ax, (title, lines) in zip(axes.flat, panels, strict=True):
        ax.set_axis_off()
        ax.set_facecolor("#ffffff")
        ax.text(0.04, 0.92, title, fontsize=16, fontweight="bold", color="#0f172a", va="top")
        ax.text(0.04, 0.82, "\n".join(lines), fontsize=12, color="#334155", va="top")
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_edgecolor("#cbd5e1")
            spine.set_linewidth(1)

    plt.tight_layout()
    plt.savefig(output_path, dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)


def write_artifacts(payload: dict, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "results.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "hallucination_detection.json").write_text(
        json.dumps(payload["hallucination_analysis"], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    report_md = _build_report_markdown(payload)
    (output_dir / "report.md").write_text(report_md, encoding="utf-8")
    hallucination_report_md = _build_hallucination_report_markdown(payload)
    (output_dir / "hallucination_report.md").write_text(hallucination_report_md, encoding="utf-8")

    scores_sorted = sorted(payload["cases"], key=lambda item: item["overall_score"])
    _render_bar_chart(
        [case["overall_score"] for case in scores_sorted],
        [case["id"] for case in scores_sorted],
        "Overall Scores by Case",
        output_dir / "overall_scores.png",
    )
    _render_metric_chart(payload["summary"]["metric_averages"], output_dir / "metric_averages.png")
    _render_distribution_chart(payload["summary"]["metric_distributions"], output_dir / "metric_distributions.png")
    _render_dashboard(payload, output_dir / "evaluation_dashboard.png")

    _render_text_panel(
        [
            "Pipeline Summary",
            f"Loaded cases: {payload['summary']['case_count']}",
            f"Judge mode: {payload['summary']['judge_mode']}",
            f"Average score: {payload['summary']['average_score']}",
            "",
            "Main outputs:",
            "- results.json",
            "- report.md",
            "- hallucination_detection.json",
            "- hallucination_report.md",
            "- evaluation_dashboard.png",
        ],
        "Evaluation Artifact Overview",
        output_dir / "development_process.png",
    )
    _render_text_panel(
        [
            f"Average score : {payload['summary']['average_score']}",
            f"Judge mode    : {payload['summary']['judge_mode']}",
            f"Case count    : {payload['summary']['case_count']}",
            "",
            "Worst 3 cases",
            *[
                f"- {case['id']} | {case['overall_score']} | {','.join(case['issue_tags']) or 'none'}"
                for case in payload["summary"]["worst_cases"]
            ],
        ],
        "Worst Case Snapshot",
        output_dir / "evaluation_snapshot.png",
    )
