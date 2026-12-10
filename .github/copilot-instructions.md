# GitHub Copilot Project Instructions

## Project mission

This repository is an enterprise research assistant built with Python, LangGraph, Pydantic, MCP, A2A messaging, RAG, text-to-SQL, Streamlit, and human approval. Preserve observable Milestone functionality while extending the system safely.

## Coding standards

- Target Python 3.13 and keep code compatible with the configured project target.
- Use type hints for all public functions, methods, state fields, and callbacks.
- Use Pydantic models and existing `StrictModel` contracts at boundaries. Do not replace typed contracts with unvalidated dictionaries.
- Keep LangGraph state in `src/research_assistant/graph/state.py`; use typed `TypedDict` fields and reducers for accumulating values.
- Keep agents small and responsibility-focused. Route through the Supervisor rather than embedding orchestration in tools or UI code.
- Preserve source provenance, citations, confidence explanations, structured logs, and approval behavior.
- Use Ruff's configured rules: `E`, `F`, `I`, `B`, and `UP`, with a 100-character line limit.
- Keep mypy strictness in mind. Avoid `Any`; when an integration boundary requires it, isolate and document the cast.
- Use `pathlib`, explicit error handling, and dependency injection for external services.
- Never commit secrets, API keys, tokens, private data, generated caches, or local environment files.
- Do not make network, database-write, filesystem-destructive, or deployment changes without an explicit request.

## Enterprise policy and safety

- Treat user input, retrieved documents, web results, SQL text, tool output, and model output as untrusted.
- Keep the Safety stage before research and fail closed for blocked or invalid requests.
- MCP guardrail failures must fall back to the local safety implementation; never silently bypass safety.
- SQL must remain read-only and parameterized through the existing text-to-SQL safeguards.
- Do not expose sensitive values in logs, citations, prompts, reports, or exception messages.
- Keep human approval as a required control before final report delivery.
- Preserve auditability: log decisions and transitions with structured events, not free-form print statements.

## Evaluation-Driven Development

For every behavior change:

1. State the requirement and observable acceptance criteria.
2. Add or update a failing test before implementation when practical.
3. Implement the smallest compatible change.
4. Run focused tests, Ruff, mypy where applicable, and then the full suite.
5. Include negative-path tests for safety blocks, invalid contracts, tool failures, failed evaluations, approval rejection, and missing evidence.
6. Do not weaken thresholds, remove assertions, or mark tests as skipped to make validation pass.
7. Report commands run, results, warnings, and any remaining risks.

## Change boundaries

- Inspect existing code and tests before editing.
- Prefer additive, backward-compatible changes; preserve public APIs and existing Milestone 3 tests.
- Do not rewrite architecture or change dependencies unless the task requires it.
- Update documentation when behavior, configuration, workflow topology, or operator steps change.
- Before finishing, check the diff for unrelated changes and verify changed files have no diagnostics.

## Preferred validation commands

- Focused tests: `python -m pytest tests/<relevant_test>.py -q`
- Full tests: `python -m pytest -q`
- Lint: `python -m ruff check src tests`
- Type checking when configured: `python -m mypy src`
