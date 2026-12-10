# LLM evaluation workflow skill

## Purpose
Use this skill to evaluate research answers before approval or delivery.

## Workflow
1. Load the versioned evaluation dataset.
2. Build typed evaluation inputs with answers and retrieved contexts.
3. Calculate deterministic correctness, relevance, faithfulness, citation, and hallucination metrics.
4. Optionally run Promptfoo, RAGAS, and LangSmith adapters when configured.
5. Apply thresholds and produce a typed report/dashboard.
6. Emit evaluation and hallucination telemetry; fail closed when required evaluation fails.

## EDD rules
- Add or update a failing evaluation before behavior changes when practical.
- Keep deterministic offline tests separate from provider-backed evaluations.
- Do not convert provider errors into passing scores.
- Preserve dataset and evaluation-definition versions.

## Validation
Run `python -m pytest tests/test_evaluation.py tests/test_evaluation_edd.py -q`.
