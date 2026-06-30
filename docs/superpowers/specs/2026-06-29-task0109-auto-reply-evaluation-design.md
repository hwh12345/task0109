# Task0109 Auto Reply Evaluation Design

## Objective

Build a runnable evaluation workflow for 20 customer-service auto replies. The workflow must convert vague business requirements into measurable metrics, score each case, compare results with human references, and output a readable report with charts and screenshots.

## Recommended Approach

Use a hybrid evaluator:

- Rule-based checks enforce hard constraints such as empty guidance, obvious pass-the-buck behavior, missing actionability, and unsupported promises.
- DeepSeek acts as the semantic judge for the four business metrics: accuracy, helpfulness, tone, and hallucination risk.
- A local mock mode provides deterministic fallback when the API is unavailable.

This approach is preferable to pure rules because "有用" and "不瞎编" depend on semantics. It is preferable to pure LLM judging because hard rules improve explainability and reduce instability.

## Inputs

- `C:/Users/16602/Downloads/eval/task0109/task3_auto_replies.json`
- `C:/Users/16602/Downloads/eval/task0109/task3_human_ref.json`
- `C:/Users/16602/Downloads/eval/task0109/task3_eval_criteria.md`

## Metrics

### Accuracy

Definition: whether the reply correctly captures the user's core problem and gives scenario-consistent guidance.

Scale: 0-5.

Signals:

- Correctly identifies the issue from the user question
- Avoids irrelevant or misleading actions
- Aligns with the human reference's problem framing

### Helpfulness

Definition: whether the reply moves resolution forward with concrete next steps and service ownership.

Scale: 0-5.

Signals:

- Gives clear next actions
- Shows proactive support rather than only deflecting
- Requests necessary information when needed

### Tone

Definition: whether the reply is polite, calm, and appropriate for customer service.

Scale: 0-5.

Signals:

- Polite greeting or acknowledgement
- No blameful or dismissive wording
- Suitable formality

### Hallucination Risk

Definition: whether the reply invents facts, certainty, capabilities, or policy details unsupported by the conversation.

Scale: 0-5, where higher is safer.

Signals:

- Does not promise unavailable actions
- Does not fabricate delivery times, system state, or policy
- Admits uncertainty when evidence is missing

## Weighting

- Accuracy: 35%
- Helpfulness: 35%
- Hallucination Risk: 20%
- Tone: 10%

Priority rationale: business decision-making should emphasize whether the answer is correct and useful first, suppress fabricated claims second, and treat tone as important but lower-order.

## Outputs

- Machine-readable case results in JSON
- Markdown report with summary, distributions, worst 3 cases, and limitations
- PNG charts for score distribution and metric comparison
- Screenshot-style PNGs for development process and evaluation result
- README documenting metrics, method, limitations, and AI tool usage

## Failure and Fallback Strategy

- If DeepSeek returns invalid JSON, retry with a stricter repair prompt.
- If the API fails repeatedly, switch to mock mode and still generate all outputs.
- Keep each case result tagged with `judge_mode` so the report is explicit about which mode produced the score.

## Limitations

- LLM judge quality depends on prompt stability.
- Some cases need hidden business policy context that the dataset does not contain.
- Human references are exemplars, not ground-truth labels, so similarity to the human answer is informative but not decisive.
- Rule checks can over-penalize concise but acceptable replies.
