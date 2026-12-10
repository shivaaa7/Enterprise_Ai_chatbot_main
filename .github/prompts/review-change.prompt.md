---
name: review-change
description: Review a proposed change for correctness, security, compatibility, observability, and evaluation coverage.
agent: review-engineer
---
# Review a change

Review the current change against: **${input:requirements:State the requirements or acceptance criteria}**

Check:

- Functional correctness and backward compatibility.
- Typed state, Pydantic strictness, and error handling.
- Safety ordering, fail-closed routing, prompt/tool injection exposure, and secret handling.
- MCP and A2A failure behavior and auditability.
- Evidence provenance, citation integrity, confidence behavior, and approval controls.
- Tests for positive, negative, and regression paths.
- Ruff, mypy, documentation, and configuration consistency.

Return findings ordered by severity with file links and actionable fixes. If no findings exist, state what was validated and identify any unverified assumptions.
