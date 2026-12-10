# Final enterprise evaluation report

**Project:** Milestone 4 enterprise research assistant  
**Evaluation date:** 2026-08-06  
**Validation mode:** deterministic local release gates plus opt-in credentialed provider workflows

## Executive result

| Measure | Result |
|---|---:|
| Full automated tests | **186 passed** |
| Enterprise scenarios | **40 passed** |
| Failed scenarios | **0** |
| Ruff and strict mypy | **Clean** |
| External credentials required | **No** |

The full regression suite remains green after activating safety-first routing, local memory,
in-process MCP, A2A handlers, durable audit storage, and pre-delivery semantic evaluation.

## Enterprise scenario coverage

The scenario matrix is implemented in [tests/test_enterprise_scenarios.py](../../tests/test_enterprise_scenarios.py).

| Capability | Scenarios | Result |
|---|---:|---|
| Evaluation | 5 | 5 passed |
| Guardrails | 5 | 5 passed |
| MCP | 5 | 5 passed |
| A2A | 5 | 5 passed |
| RAG | 5 | 5 passed |
| Text-to-SQL | 5 | 5 passed |
| Governance | 5 | 5 passed |
| Approval Workflow | 5 | 5 passed |
| **Total** | **40** | **40 passed** |

### Controls exercised

- Evaluation dataset loading, input normalization, invalid scores, and missing answers.
- Prompt injection, jailbreak, PII escalation/redaction, benign input, and unsafe SQL guardrails.
- MCP initialization requirements, schema-validated calls, discovery, and sanitized errors.
- A2A explicit routing, capability routing, missing handlers, unsupported capabilities, and correlation IDs.
- RAG metadata/provenance preservation, deterministic embeddings, empty documents, and chunk bounds.
- Text-to-SQL SELECT-only enforcement, DDL/DML rejection, comment rejection, statement stacking rejection, and bounded execution.
- Governance event counting, durable JSONL persistence, correlation IDs, and redacted payload handling.
- Approval, rejection termination, reviewer-comment revision, and response validation contracts.

## Demonstration trace

The sample flow is documented in [enterprise_demo.md](enterprise_demo.md):

`User Query → Safety → Supervisor → Memory → Research → Writer → Output Safety → Evaluation → Approval → Final Output`

The demonstration records an allowed sales question, cited research evidence, passing evaluation metrics, governance events, an approved review, and a final evidence-backed response. It also documents fail-closed negative paths for injection, PII, failed evaluation, and rejected approval.

## Acceptance criteria

- At least 40 enterprise scenarios: **met (40)**.
- All requested capability categories covered: **met (8 of 8)**.
- Deterministic demonstration supplied: **met**.
- Full test suite remains green: **met (186 passed)**.
- No test weakens an existing assertion or requires a live service: **met**.

## Known warning and residual risks

The suite emits one existing `LangChainPendingDeprecationWarning` from the installed LangGraph cache serializer concerning the future `allowed_objects` default. It does not fail tests and is outside the enterprise scenario changes.

Promptfoo and RAGAS CI now evaluate application-generated reports rather than golden answers.
LangSmith has a manually dispatched credentialed smoke workflow. Those external provider runs
remain environment-dependent and were not invoked during this local validation.

## Reproduction

The final Python 3.13 run completed with 186 passing tests. Ruff, strict mypy across 86 source
files, and the documentation validator completed with no findings.
