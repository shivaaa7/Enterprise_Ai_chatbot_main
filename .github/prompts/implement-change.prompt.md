---
name: implement-change
description: Implement a scoped feature or bug fix using typed contracts, enterprise safety controls, and evaluation-driven development.
agent: research-engineer
---
# Implement a change

Implement the requested change: **${input:change:Describe the feature or bug fix}**

## Required process

1. Inspect the relevant source files, tests, configuration, and architecture documentation.
2. Identify affected public contracts, workflow nodes, state fields, tools, and compatibility constraints.
3. Write acceptance criteria and add focused tests for happy paths and failure paths.
4. Implement the smallest backward-compatible change.
5. Preserve Safety → Research → Evaluation → Writer → Approval ordering where the workflow is involved.
6. Validate typed Pydantic boundaries, MCP error fallback, A2A message routing, citations, and structured logging where applicable.
7. Run focused tests, Ruff, and the full test suite.
8. Summarize changed files, validation evidence, and residual risks.

Do not remove existing tests or weaken assertions. Do not commit secrets or unrelated formatting changes.
