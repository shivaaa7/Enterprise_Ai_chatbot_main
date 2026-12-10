---
name: generate-documentation
description: Generate accurate architecture, workflow, API, configuration, or operator documentation from verified repository behavior.
agent: documentation-engineer
---
# Generate documentation

Document: **${input:scope:Describe the component, workflow, API, or operational topic}**

## Rules

1. Inspect source, tests, configuration, and existing documentation before writing.
2. Separate verified behavior from recommendations and clearly label assumptions.
3. Include typed inputs/outputs, workflow transitions, safety controls, evaluation gates, MCP/A2A boundaries, approval behavior, and failure handling when relevant.
4. Include configuration names without exposing secret values.
5. Prefer Mermaid diagrams for architecture or sequence flows when they improve clarity.
6. Add examples that match actual schemas and commands.
7. Update the nearest existing document rather than duplicating conflicting guidance.
8. Validate links, commands, file paths, and code examples before finishing.

Do not claim tests, deployments, integrations, or guarantees that were not verified in the repository.
