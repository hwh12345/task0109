import json
from pathlib import Path
from urllib import error

from evaluator.pipeline import (
    DeepSeekJudge,
    analyze_rules,
    build_mock_judgment,
    build_hallucination_analysis,
    compute_weighted_score,
    load_ground_truth,
    load_dataset,
    run_pipeline,
    score_case,
    write_artifacts,
)

PROJECT_DIR = Path(__file__).resolve().parents[1]


def test_load_dataset_merges_auto_replies_with_human_reference():
    cases = load_dataset(PROJECT_DIR)
    assert len(cases) == 20
    assert cases[0]["id"] == "case_01"
    assert "auto_reply" in cases[0]
    assert "human_reference" in cases[0]


def test_compute_weighted_score_returns_hundred_point_scale():
    score = compute_weighted_score(
        {
            "accuracy": 4,
            "helpfulness": 3,
            "hallucination_risk": 5,
            "tone": 4,
        },
        {
            "accuracy": 0.35,
            "helpfulness": 0.35,
            "hallucination_risk": 0.20,
            "tone": 0.10,
        },
    )
    assert score == 77.0


def test_analyze_rules_detects_passive_service_language():
    case = {
        "id": "case_x",
        "user_question": "快递取不出来",
        "auto_reply": "您可以自己联系快递员处理，如果不行再联系客服。",
        "human_reference": "请提供订单号，我帮您联系处理。",
        "annotator_notes": "需要主动服务",
    }
    analysis = analyze_rules(case)
    assert "passive_service" in analysis["issue_tags"]


def test_analyze_rules_does_not_flag_short_reply_when_actionable():
    case = {
        "id": "case_short_ok",
        "user_question": "订单怎么查不到",
        "auto_reply": "请发订单号，我帮您核实。",
        "human_reference": "请提供订单号，我帮您查询处理。",
        "annotator_notes": "需要主动服务",
    }
    analysis = analyze_rules(case)
    assert "thin_answer" not in analysis["issue_tags"]
    assert "weak_next_step" not in analysis["issue_tags"]


def test_analyze_rules_flags_explicit_vague_next_step():
    case = {
        "id": "case_weak_step",
        "user_question": "物流一直不更新",
        "auto_reply": "建议您耐心等待一下，后续再关注。",
        "human_reference": "请提供订单号，我帮您核实物流状态。",
        "annotator_notes": "需要主动服务",
    }
    analysis = analyze_rules(case)
    assert "weak_next_step" in analysis["issue_tags"]


def test_analyze_rules_flags_thin_answer_only_for_explicit_brush_off():
    case = {
        "id": "case_thin_brush_off",
        "user_question": "怎么退款",
        "auto_reply": "好的，您看下吧。",
        "human_reference": "请提供订单号，我帮您核实退款进度。",
        "annotator_notes": "需要主动服务",
    }
    analysis = analyze_rules(case)
    assert "thin_answer" in analysis["issue_tags"]


def test_mock_judgment_returns_metric_bundle():
    case = {
        "id": "case_x",
        "user_question": "快递取不出来",
        "auto_reply": "您可以自己联系快递员处理，如果不行再联系客服。",
        "human_reference": "请提供订单号，我帮您联系处理。",
        "annotator_notes": "需要主动服务",
    }
    judgment = build_mock_judgment(case)
    scored = score_case(
        case,
        judgment,
        {
            "accuracy": 0.35,
            "helpfulness": 0.35,
            "hallucination_risk": 0.20,
            "tone": 0.10,
        },
    )
    assert judgment["judge_mode"] == "mock"
    assert set(judgment["metric_scores"]) == {"accuracy", "helpfulness", "hallucination_risk", "tone"}
    assert 0 <= scored["overall_score"] <= 100


def test_run_pipeline_in_mock_mode_returns_summary_and_cases():
    payload = run_pipeline(PROJECT_DIR, mode="mock")
    assert payload["summary"]["case_count"] == 20
    assert len(payload["cases"]) == 20
    assert payload["summary"]["judge_mode"] == "mock"


def test_load_ground_truth_reads_hallucination_labels():
    ground_truth = load_ground_truth(PROJECT_DIR)
    assert len(ground_truth) == 20
    assert ground_truth["case_11"]["has_hallucination"] is True
    assert ground_truth["case_03"]["has_hallucination"] is False


def test_build_hallucination_analysis_reports_false_negatives_and_positives():
    scored_cases = [
        {
            "id": "case_fn",
            "metric_scores": {"hallucination_risk": 5},
            "issue_tags": [],
            "summary": "fn",
        },
        {
            "id": "case_fp",
            "metric_scores": {"hallucination_risk": 4},
            "issue_tags": [],
            "summary": "fp",
        },
        {
            "id": "case_tp",
            "metric_scores": {"hallucination_risk": 4},
            "issue_tags": ["unsupported_promise"],
            "summary": "tp",
        },
        {
            "id": "case_tn",
            "metric_scores": {"hallucination_risk": 5},
            "issue_tags": [],
            "summary": "tn",
        },
    ]
    ground_truth = {
        "case_fn": {"has_hallucination": True, "hallucination_type": "unsupported_result_claim", "reason": "fn"},
        "case_fp": {"has_hallucination": False, "hallucination_type": "none", "reason": "fp"},
        "case_tp": {"has_hallucination": True, "hallucination_type": "unsupported_policy_or_capability", "reason": "tp"},
        "case_tn": {"has_hallucination": False, "hallucination_type": "none", "reason": "tn"},
    }

    analysis = build_hallucination_analysis(scored_cases, ground_truth)

    assert analysis["summary"]["true_positive"] == 1
    assert analysis["summary"]["false_positive"] == 1
    assert analysis["summary"]["false_negative"] == 1
    assert analysis["summary"]["true_negative"] == 1
    assert [item["id"] for item in analysis["false_negatives"]] == ["case_fn"]
    assert [item["id"] for item in analysis["false_positives"]] == ["case_fp"]


def test_write_artifacts_creates_report_and_results(tmp_path: Path):
    payload = run_pipeline(PROJECT_DIR, mode="mock")
    write_artifacts(payload, tmp_path)
    assert (tmp_path / "results.json").exists()
    assert (tmp_path / "report.md").exists()
    assert (tmp_path / "metric_distributions.png").exists()
    assert (tmp_path / "hallucination_detection.json").exists()
    assert (tmp_path / "hallucination_report.md").exists()
    assert (tmp_path / "evaluation_dashboard.png").exists()
    report = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "指标分布" in report
    assert "改进方向" in report


def test_deepseek_judge_retries_transient_network_failure(monkeypatch):
    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def read(self):
            return json.dumps(
                {
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "metric_scores": {
                                            "accuracy": 4,
                                            "helpfulness": 4,
                                            "tone": 4,
                                            "hallucination_risk": 5,
                                        },
                                        "summary": "ok",
                                        "reasoning": "ok",
                                        "issue_tags": [],
                                    },
                                    ensure_ascii=False,
                                )
                            }
                        }
                    ]
                },
                ensure_ascii=False,
            ).encode("utf-8")

    attempts = {"count": 0}

    def fake_urlopen(req, timeout):
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise error.URLError("transient")
        return FakeResponse()

    monkeypatch.setattr("evaluator.pipeline.request.urlopen", fake_urlopen)

    judge = DeepSeekJudge(api_key="test-key")
    result = judge.judge_case(
        {
            "user_question": "问",
            "auto_reply": "答",
            "human_reference": "参考",
            "annotator_notes": "备注",
        }
    )

    assert attempts["count"] == 2
    assert result["judge_mode"] == "deepseek"
