from __future__ import annotations

import pytest

from research_assistant.agents import SupervisorAgent, SupervisorInput, SupervisorOutput


def test_supervisor_routes_new_request_to_researcher() -> None:
    result = SupervisorAgent(configure_logging=False).run(
        SupervisorInput(query="Analyze competitor pricing")
    )

    assert result.next_agent == "researcher"
    assert result.required_tools == ["competitor_analysis_tool", "web_research"]
    assert len(result.task_plan) == 2
    assert "targeted research" in result.rationale


@pytest.mark.parametrize(
    ("query", "expected_tools"),
    [
        (
            "Compare competitor capabilities and positioning",
            ["competitor_analysis_tool", "web_research"],
        ),
        (
            "Analyze quarterly sales trends and revenue performance",
            ["sql", "sales_analysis_tool"],
        ),
        (
            "Summarize enterprise AI market trends",
            ["web_research", "knowledge_base"],
        ),
        (
            "Compare competitors, market trends, and sales revenue",
            ["web_research", "competitor_analysis_tool", "sql", "knowledge_base"],
        ),
    ],
)
def test_supervisor_routes_query_types_to_required_tools(
    query: str, expected_tools: list[str]
) -> None:
    result = SupervisorAgent(configure_logging=False).run({"query": query})

    assert result.next_agent == "researcher"
    assert result.required_tools == expected_tools
    assert len(result.task_plan) == len(expected_tools)


def test_supervisor_routes_workflow_stages() -> None:
    agent = SupervisorAgent(configure_logging=False)

    assert agent.run({"query": "q", "research_complete": True}).next_agent == "writer"
    assert agent.run(
        {"query": "q", "research_complete": True, "report_ready": True}
    ).next_agent == "approval"
    assert agent.run(
        {
            "query": "q",
            "research_complete": True,
            "report_ready": True,
            "approval_complete": True,
        }
    ).next_agent == "end"


def test_supervisor_validates_model_backed_structured_output() -> None:
    class FakePlanner:
        def plan(self, request: SupervisorInput) -> dict[str, object]:
            return {
                "next_agent": "researcher",
                "task_plan": [f"Research: {request.query}"],
                "required_tools": ["web_research", "knowledge_base"],
                "rationale": "The request needs evidence.",
            }

    result = SupervisorAgent(FakePlanner(), configure_logging=False).run({"query": "market"})

    assert isinstance(result, SupervisorOutput)
    assert result.next_agent == "researcher"
    assert result.task_plan == ["Research: market"]
    assert result.required_tools == ["web_research", "knowledge_base"]


def test_supervisor_emits_structured_routing_log(monkeypatch) -> None:
    events: list[tuple[str, dict[str, object]]] = []

    def capture_event(logger, event: str, **fields: object) -> None:
        events.append((event, fields))

    monkeypatch.setattr("research_assistant.agents.supervisor.log_event", capture_event)

    SupervisorAgent(configure_logging=False).run({"query": "Analyze sales revenue"})

    routing_event = next(item for item in events if item[0] == "routing.decision")
    assert routing_event[1]["query_type"] == "sales"
    assert routing_event[1]["required_tools"] == ["sql", "sales_analysis_tool"]
    assert routing_event[1]["next_agent"] == "researcher"
    assert routing_event[1]["task_plan"]
