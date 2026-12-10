# Enterprise API reference

This document describes the typed public boundaries used by the governance platform.

## Evaluation

Implementation: [evaluation/service.py](../../src/research_assistant/evaluation/service.py)

- `EvaluationService.evaluate(answers, contexts)` loads the versioned dataset and returns an `EvaluationReport`.
- `evaluate_live_report(...)` uses `SemanticJudgeAdapter` to score correctness, faithfulness,
	groundedness, hallucination-free support, and answer relevancy against the query and evidence.
- The live Quality gate passes only when all five semantic scores meet their configured thresholds.
- Live semantic evaluation requires `OPENAI_API_KEY` and uses `OPENAI_MODEL` (default
	`gpt-4o-mini`); unavailable, failed, malformed, or partial judge responses fail closed.
- `EvaluationReport` contains case results, metric averages, pass rate, status, integrations, and errors.
- Offline dataset regression remains deterministic for reproducible CI; optional provider adapters
	support Promptfoo, RAGAS, and LangSmith.
- Provider failures remain explicit and never become passing scores.

## Safety

Implementation: [safety/agent.py](../../src/research_assistant/safety/agent.py)

- `SafetyAgent.run(text)` evaluates input safety.
- `SafetyAgent.inspect_input(text)` evaluates PII and input policy findings.
- `SafetyAgent.inspect_sql(query)` validates SQL safety.
- `SafetyAgent.filter_response(text)` redacts or escalates unsafe output.
- Blocked requests must stop before research.

## MCP

Implementation: [mcp/server.py](../../src/research_assistant/mcp/server.py)

- `MCPServer.handle(request)` processes JSON-RPC requests.
- `tools/list` returns registered tools.
- `tools/call` validates the tool name and invokes the registered handler.
- `MCPContextStore` shares typed session context.
- Unknown tools and handler failures return structured errors.

## A2A

Implementation: [communication/routing.py](../../src/research_assistant/communication/routing.py)

- `AgentRegistry` discovers agents and capabilities.
- `MessageRouter.route(message)` performs explicit or capability-based routing.
- `AgentMessage` carries sender, recipient, capability, payload, and correlation information.
- Routing failures are represented by typed errors or failed responses and are logged.

## Text-to-SQL

Implementation: [text_to_sql/service.py](../../src/research_assistant/text_to_sql/service.py)

- `SQLValidator.validate(query)` permits only one read-only `SELECT` statement.
- `TextToSQLService.execute(query)` validates, bounds, executes, and returns a typed `SQLResult`.
- Comments, stacked statements, DDL, and DML are rejected.

## Governance and observability

Implementations: [governance/api.py](../../src/research_assistant/governance/api.py), [observability/service.py](../../src/research_assistant/observability/service.py)

- `ObservabilityService.track(...)` records typed, redacted events.
- `GovernanceAPI.get_dashboard()` returns provider-neutral operational metrics.
- `GovernanceAPI.list_events(...)` supports typed event filtering.
- Correlation identifiers connect safety, research, evaluation, and approval events.

## Approval

Implementation: [graph/workflow.py](../../src/research_assistant/graph/workflow.py)

- Approved reports proceed to final delivery.
- Rejected or request-change decisions route back to revision.
- Approval responses require comments for non-approval decisions.
