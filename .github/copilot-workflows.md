# Copilot Development Workflows

These workflows define the recommended way to use GitHub Copilot with the research assistant. They are designed around coding standards, enterprise controls, and Evaluation-Driven Development (EDD).

## 1. Feature or bug-fix workflow

1. Use `implement-change` with a concise requirement.
2. Inspect architecture, contracts, and existing tests.
3. Define acceptance criteria and risk boundaries.
4. Use `generate-tests` to create regression and negative-path coverage.
5. Implement the smallest compatible change.
6. Use `review-change` before merging.
7. Use `run-validation` and record the evidence in the pull request.
8. Use `generate-documentation` when behavior or operations change.

## 2. Agent/workflow change workflow

1. Identify the state schema and graph topology.
2. Preserve typed state and explicit conditional routes.
3. Verify Safety precedes research and failed safety/evaluation paths terminate safely.
4. Test local fallback when MCP is unavailable or malformed.
5. Test A2A delivery, routing errors, and state persistence.
6. Verify memory, writer, human approval, and request-change compatibility.

## 3. Tool or data integration workflow

1. Define strict input/output models and provenance requirements.
2. Use deterministic fakes in tests; never require live credentials.
3. Validate read-only SQL and untrusted tool output.
4. Test timeout, malformed response, empty result, and permission failure behavior.
5. Confirm structured logs do not contain secrets or sensitive values.

## 4. Test-generation workflow

- Start from observable acceptance criteria.
- Prefer unit tests for contracts and agents, integration tests for graph boundaries, and end-to-end tests only for stable user-visible flows.
- Include a regression test for every fixed defect.
- Keep tests deterministic and independent.
- Require focused tests plus `python -m pytest -q` and `python -m ruff check src tests` before completion.

## 5. Documentation workflow

- Document verified behavior from source and tests.
- Keep architecture, workflow topology, configuration, safety, evaluation, and operator instructions synchronized.
- Include failure handling and approval controls.
- Never include credentials or claim unverified guarantees.

## Pull request evidence

Every Copilot-assisted change should include:

- Requirement and acceptance criteria.
- Summary of implementation and compatibility impact.
- Tests added or updated.
- Validation commands and results.
- Security, privacy, and operational considerations.
- Documentation updates or an explanation of why none were needed.
