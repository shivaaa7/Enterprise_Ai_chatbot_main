---
name: generate-pull-request
description: Generate an evidence-based pull request description from the current repository changes.
agent: documentation-engineer
---
# Generate pull request description

Review the current diff, changed tests, documentation, and validation evidence. Produce a pull request description with:

1. Requirement and acceptance criteria.
2. Implementation summary.
3. Files and public APIs changed.
4. Positive, negative, and regression tests.
5. Exact validation commands and results.
6. Security, privacy, Responsible AI, and governance considerations.
7. Observability, deployment, and compatibility impact.
8. Known warnings, risks, and unverified assumptions.

Do not claim a test, deployment, provider integration, or security guarantee unless it is verified in the repository or in the supplied command output.
