---
name: generate-tests
description: Generate evaluation-driven pytest coverage for a research assistant feature, agent, workflow, tool, or integration.
agent: test-engineer
---
# Generate tests

Create tests for: **${input:behavior:Describe the behavior to verify}**

Use the repository's existing pytest conventions and test fixtures. Before editing, inspect the implementation and neighboring tests.

Cover:

- Contract validation and typed state transitions.
- Successful behavior with deterministic fakes for model, MCP, A2A, web, memory, and database boundaries.
- Safety blocking and fail-closed behavior.
- Evaluation failure, missing evidence, malformed tool output, and dependency failures.
- Approval, rejection, and request-change paths when applicable.
- Citation/source provenance and structured logging when observable.

Follow EDD: define acceptance criteria, add a regression test, run focused tests, then run the full suite and Ruff. Never use live network services, real credentials, sleeps, or brittle timing assertions.
