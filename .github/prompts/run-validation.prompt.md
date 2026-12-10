---
name: run-validation
description: Run the project's focused or full evaluation-driven validation workflow and summarize evidence without changing production behavior.
agent: validation-engineer
---
# Run validation

Validate: **${input:scope:Describe the tests, feature, or workflow to validate}**

Run the narrowest relevant tests first, followed by Ruff and the full pytest suite. Inspect failures instead of masking them. Check diagnostics for changed files. For workflow changes, verify safety routing, evaluation routing, A2A state persistence, MCP fallback, memory compatibility, and approval behavior. Report exact commands, pass/fail counts, warnings, and unresolved risks.
