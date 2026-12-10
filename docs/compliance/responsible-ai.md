# Responsible AI control matrix

| Control | Implementation | Evidence |
|---|---|---|
| Prompt injection detection | `SafetyAgent` and local detectors | `tests/test_safety.py` |
| Jailbreak detection | Safety detector policy | `tests/test_safety.py` |
| PII detection and redaction | Safety response filtering | `tests/test_safety.py` |
| Unsafe SQL prevention | `SQLValidator` and safety SQL inspection | `tests/test_text_to_sql.py` |
| Evidence provenance | RAG metadata, citations, and source references | `tests/test_rag_pipeline.py`, `tests/test_citations.py` |
| Hallucination evaluation | Deterministic metric and optional provider adapters | `tests/test_evaluation.py`, `tests/test_evaluation_edd.py` |
| Human approval | Typed approval response and workflow routing | `tests/test_workflow.py`, `tests/test_workflow_upgrade.py` |
| Fail-closed evaluation | Failed evaluation routes to workflow end | `tests/test_workflow_upgrade.py` |
| Structured auditability | JSON logging and observability events | `tests/test_observability.py`, `tests/test_observability_layer.py` |
| Governance dashboard | Typed event aggregation and filtering | `tests/test_observability_layer.py`, `tests/test_enterprise_scenarios.py` |

## Policy requirements

- Treat user input, retrieved documents, web results, SQL, tool output, and model output as untrusted.
- Keep safety before research and fail closed on blocked or invalid requests.
- Keep SQL read-only and parameterized.
- Redact sensitive values from logs, citations, prompts, reports, and error messages.
- Require human approval before final report delivery.
- Preserve evidence provenance, confidence explanations, and structured decision events.

## Validation

Run `python -m pytest -q` and `python scripts/validate_documentation.py` before release.
