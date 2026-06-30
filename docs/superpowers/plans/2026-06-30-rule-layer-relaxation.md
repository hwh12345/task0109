# Rule Layer Relaxation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Relax rule-layer detection so `thin_answer` and `weak_next_step` are only triggered by explicit vague or deflecting signals.

**Architecture:** Keep the existing `analyze_rules()` entry point and tighten only the heuristics around short replies and weak next steps. Lock behavior with focused tests first, then update documentation to reflect the new scope and remaining tradeoff.

**Tech Stack:** Python, pytest

## Global Constraints

- Preserve existing rule tags and mock scoring structure unless a test proves the behavior should change.
- Use TDD: write failing tests before changing rule logic.
- Keep the implementation small and localized to `evaluator/pipeline.py`, tests, and documentation.

---

### Task 1: Tighten Rule Triggers

**Files:**
- Modify: `C:\Users\16602\PycharmProjects\tasks\task0109\tests\test_pipeline.py`
- Modify: `C:\Users\16602\PycharmProjects\tasks\task0109\evaluator\pipeline.py`
- Modify: `C:\Users\16602\PycharmProjects\tasks\task0109\README.md`

**Interfaces:**
- Consumes: `analyze_rules(case: dict) -> dict`
- Produces: stricter `thin_answer` and `weak_next_step` tagging behavior

- [ ] **Step 1: Write the failing tests**
- [ ] **Step 2: Run targeted pytest and confirm the new tests fail under current logic**
- [ ] **Step 3: Update `analyze_rules()` to require explicit vague or deflecting signals**
- [ ] **Step 4: Re-run targeted pytest until green**
- [ ] **Step 5: Update README/report wording to match the new behavior**
