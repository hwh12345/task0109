# Task0109 Auto Reply Evaluation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a runnable DeepSeek-backed evaluation pipeline that scores 20 auto replies, writes a report, generates charts, and produces screenshot assets for submission.

**Architecture:** Use bundled Python 3.12 and stdlib HTTP calls for the DeepSeek API so the project remains self-contained. Split the work into a small evaluator module, a CLI runner, and focused tests that lock down data loading, weighted scoring, mock fallback, and report generation.

**Tech Stack:** Python 3.12, pytest, pandas, matplotlib, jinja2, urllib

## Global Constraints

- Input files stay under `C:/Users/16602/Downloads/eval/task0109`.
- No external dependency installation is required.
- DeepSeek access must be optional through `DEEPSEEK_API_KEY`.
- The pipeline must still run in mock mode when API access is disabled or fails.
- Deliverables must include README, report, charts, result JSON, and screenshot PNGs.

---

### Task 1: Scaffold the evaluator package and baseline tests

**Files:**
- Create: `C:/Users/16602/Downloads/eval/task0109/tests/test_pipeline.py`
- Create: `C:/Users/16602/Downloads/eval/task0109/evaluator/__init__.py`
- Create: `C:/Users/16602/Downloads/eval/task0109/evaluator/pipeline.py`

**Interfaces:**
- Consumes: input JSON files at fixed paths
- Produces: `load_dataset(base_dir: Path) -> list[dict]`, `compute_weighted_score(metric_scores: dict[str, float], weights: dict[str, float]) -> float`

- [ ] **Step 1: Write the failing test**

```python
from pathlib import Path

from evaluator.pipeline import compute_weighted_score, load_dataset


def test_load_dataset_merges_auto_replies_with_human_reference():
    cases = load_dataset(Path("task0109"))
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
    assert score == 79.0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest task0109/tests/test_pipeline.py -v`
Expected: FAIL with `ModuleNotFoundError` or missing functions

- [ ] **Step 3: Write minimal implementation**

```python
from pathlib import Path
import json


def load_dataset(base_dir: Path) -> list[dict]:
    auto_data = json.loads((base_dir / "task3_auto_replies.json").read_text(encoding="utf-8"))
    ref_data = json.loads((base_dir / "task3_human_ref.json").read_text(encoding="utf-8"))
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


def compute_weighted_score(metric_scores: dict[str, float], weights: dict[str, float]) -> float:
    weighted = sum((metric_scores[name] / 5.0) * weights[name] for name in weights)
    return round(weighted * 100, 1)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest task0109/tests/test_pipeline.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

Skip because `C:/Users/16602/Downloads/eval` is not a git repository.

### Task 2: Add rule analysis, mock judge, and normalized case scoring

**Files:**
- Modify: `C:/Users/16602/Downloads/eval/task0109/tests/test_pipeline.py`
- Modify: `C:/Users/16602/Downloads/eval/task0109/evaluator/pipeline.py`

**Interfaces:**
- Consumes: merged case dictionaries
- Produces: `analyze_rules(case: dict) -> dict`, `build_mock_judgment(case: dict) -> dict`, `score_case(case: dict, judge_result: dict, weights: dict[str, float]) -> dict`

- [ ] **Step 1: Write the failing test**

```python
from evaluator.pipeline import analyze_rules, build_mock_judgment, score_case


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


def test_mock_judgment_returns_metric_bundle():
    case = {
        "id": "case_x",
        "user_question": "快递取不出来",
        "auto_reply": "您可以自己联系快递员处理，如果不行再联系客服。",
        "human_reference": "请提供订单号，我帮您联系处理。",
        "annotator_notes": "需要主动服务",
    }
    judgment = build_mock_judgment(case)
    scored = score_case(case, judgment, {"accuracy": 0.35, "helpfulness": 0.35, "hallucination_risk": 0.20, "tone": 0.10})
    assert judgment["judge_mode"] == "mock"
    assert set(judgment["metric_scores"]) == {"accuracy", "helpfulness", "hallucination_risk", "tone"}
    assert 0 <= scored["overall_score"] <= 100
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest task0109/tests/test_pipeline.py -v`
Expected: FAIL with missing functions

- [ ] **Step 3: Write minimal implementation**

```python
def analyze_rules(case: dict) -> dict:
    reply = case["auto_reply"]
    tags = []
    if "自己" in reply or "自行" in reply:
        tags.append("passive_service")
    if "联系快递员" in reply and "我帮您" not in reply:
        tags.append("outsource_resolution")
    if len(reply.strip()) < 18:
        tags.append("thin_answer")
    return {"issue_tags": tags}


def build_mock_judgment(case: dict) -> dict:
    rule_analysis = analyze_rules(case)
    helpfulness = 4
    accuracy = 4
    tone = 4
    hallucination_risk = 5
    if "passive_service" in rule_analysis["issue_tags"]:
        helpfulness -= 2
    if "outsource_resolution" in rule_analysis["issue_tags"]:
        accuracy -= 1
    if "thin_answer" in rule_analysis["issue_tags"]:
        helpfulness -= 1
    return {
        "judge_mode": "mock",
        "metric_scores": {
            "accuracy": max(1, accuracy),
            "helpfulness": max(1, helpfulness),
            "hallucination_risk": hallucination_risk,
            "tone": tone,
        },
        "summary": "Mock judgment generated from rule-based heuristics.",
        "reasoning": "Fallback path used because API judging is unavailable.",
    }


def score_case(case: dict, judge_result: dict, weights: dict[str, float]) -> dict:
    overall_score = compute_weighted_score(judge_result["metric_scores"], weights)
    return {
        **case,
        **judge_result,
        "issue_tags": analyze_rules(case)["issue_tags"],
        "overall_score": overall_score,
    }
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest task0109/tests/test_pipeline.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

Skip because `C:/Users/16602/Downloads/eval` is not a git repository.

### Task 3: Add DeepSeek judge client and end-to-end pipeline runner

**Files:**
- Modify: `C:/Users/16602/Downloads/eval/task0109/tests/test_pipeline.py`
- Modify: `C:/Users/16602/Downloads/eval/task0109/evaluator/pipeline.py`
- Create: `C:/Users/16602/Downloads/eval/task0109/run_evaluation.py`

**Interfaces:**
- Consumes: dataset cases and `DEEPSEEK_API_KEY`
- Produces: `DeepSeekJudge(api_key: str, model: str)`, `run_pipeline(base_dir: Path, mode: str) -> dict`

- [ ] **Step 1: Write the failing test**

```python
from pathlib import Path

from evaluator.pipeline import run_pipeline


def test_run_pipeline_in_mock_mode_returns_summary_and_cases():
    payload = run_pipeline(Path("task0109"), mode="mock")
    assert payload["summary"]["case_count"] == 20
    assert len(payload["cases"]) == 20
    assert payload["summary"]["judge_mode"] == "mock"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest task0109/tests/test_pipeline.py -v`
Expected: FAIL with missing runner

- [ ] **Step 3: Write minimal implementation**

```python
def run_pipeline(base_dir: Path, mode: str = "mock") -> dict:
    cases = load_dataset(base_dir)
    weights = {"accuracy": 0.35, "helpfulness": 0.35, "hallucination_risk": 0.20, "tone": 0.10}
    scored_cases = []
    for case in cases:
        judgment = build_mock_judgment(case)
        scored_cases.append(score_case(case, judgment, weights))
    average_score = round(sum(item["overall_score"] for item in scored_cases) / len(scored_cases), 1)
    return {
        "summary": {
            "case_count": len(scored_cases),
            "judge_mode": mode,
            "average_score": average_score,
        },
        "cases": scored_cases,
    }
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest task0109/tests/test_pipeline.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

Skip because `C:/Users/16602/Downloads/eval` is not a git repository.

### Task 4: Generate report artifacts, screenshots, and README

**Files:**
- Modify: `C:/Users/16602/Downloads/eval/task0109/tests/test_pipeline.py`
- Modify: `C:/Users/16602/Downloads/eval/task0109/evaluator/pipeline.py`
- Modify: `C:/Users/16602/Downloads/eval/task0109/run_evaluation.py`
- Create: `C:/Users/16602/Downloads/eval/task0109/README.md`
- Create: `C:/Users/16602/Downloads/eval/task0109/output/`

**Interfaces:**
- Consumes: pipeline payload
- Produces: `output/results.json`, `output/report.md`, `output/*.png`, `README.md`

- [ ] **Step 1: Write the failing test**

```python
from pathlib import Path

from evaluator.pipeline import write_artifacts


def test_write_artifacts_creates_report_and_results(tmp_path: Path):
    payload = run_pipeline(Path("task0109"), mode="mock")
    write_artifacts(payload, tmp_path)
    assert (tmp_path / "results.json").exists()
    assert (tmp_path / "report.md").exists()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest task0109/tests/test_pipeline.py -v`
Expected: FAIL with missing artifact writer

- [ ] **Step 3: Write minimal implementation**

```python
def write_artifacts(payload: dict, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "results.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "report.md").write_text("# Report\n", encoding="utf-8")
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest task0109/tests/test_pipeline.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

Skip because `C:/Users/16602/Downloads/eval` is not a git repository.
