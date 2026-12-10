from __future__ import annotations

from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from research_assistant.agents import (
    ResearcherOutput,
    SupervisorAgent,
    WriterAgent,
)
from research_assistant.graph import ResearchWorkflow, create_research_workflow
from research_assistant.models import (
    ApprovalResponse,
    ApprovalStatus,
    MemoryRecall,
    ResearchFindings,
    SourceReference,
)


class FakeResearcher:
    def __init__(self) -> None:
        self.last_request: dict[str, object] | None = None

    def run(self, request: dict[str, object]) -> ResearcherOutput:
        self.last_request = request
        findings = ResearchFindings(
            summary=f"Findings for {request['query']}",
            key_findings=["External market evidence.", "Internal RAG evidence."],
            sources=[
                SourceReference(
                    source="research.example",
                    title="Market Outlook",
                    locator="https://research.example/market-outlook",
                    excerpt="External market evidence.",
                ),
                SourceReference(
                    source="internal-market-report.pdf",
                    title="Internal Market Report",
                    excerpt="Internal RAG evidence.",
                ),
            ],
            confidence=0.9,
        )
        return ResearcherOutput(findings=findings, completed_tools=["web_research"])


class FakeResearcherWithToolFailures:
    """Simulate a researcher whose external tools fail (e.g. invalid API keys)."""

    def run(self, request: dict[str, object]) -> ResearcherOutput:
        findings = ResearchFindings(
            summary=f"Findings for {request['query']}",
            key_findings=["Only local evidence was available."],
            confidence=0.2,
        )
        return ResearcherOutput(
            findings=findings,
            completed_tools=[],
            errors=["sql: SQLGenerationError", "web_research: RuntimeError"],
        )


def test_state_graph_surfaces_researcher_tool_errors() -> None:
    """Tool failures must reach graph state instead of being silently dropped."""
    workflow = create_research_workflow(
        SupervisorAgent(configure_logging=False),  # type: ignore[arg-type]
        FakeResearcherWithToolFailures(),  # type: ignore[arg-type]
        WriterAgent(configure_logging=False),
        approval_handler=lambda _report: ApprovalResponse(
            status=ApprovalStatus.APPROVED, reviewer_id="reviewer-1"
        ),
    )

    result = workflow.invoke({"user_query": "Analyze the market"})

    assert result["research_errors"] == [
        "sql: SQLGenerationError",
        "web_research: RuntimeError",
    ]
    assert result["research_status"] == "failed"
    assert result.get("report") is None


def test_state_graph_runs_memory_research_writer_and_approval() -> None:
    def approve(_report):
        return ApprovalResponse(
            status=ApprovalStatus.APPROVED,
            reviewer_id="reviewer-1",
            comments="Approved.",
        )

    researcher = FakeResearcher()
    workflow = create_research_workflow(
        SupervisorAgent(configure_logging=False),  # type: ignore[arg-type]
        researcher,  # type: ignore[arg-type]
        WriterAgent(configure_logging=False),
        memory_loader=lambda query: MemoryRecall(),
        approval_handler=approve,
    )

    result = workflow.invoke({"user_query": "Analyze the market"})

    assert result["task_plan"]
    assert result["required_tools"] == ["web_research", "knowledge_base"]
    assert researcher.last_request is not None
    assert researcher.last_request["required_tools"] == [
        "web_research",
        "knowledge_base",
    ]
    assert result["memory_context"] is not None
    assert result["findings"] is not None
    assert result["research_findings"] is result["findings"]
    assert len(result["research_findings"].sources) == 2
    assert result["report"] is not None
    assert "https://research.example/market-outlook" in result["report"].sections["References"]
    assert result["approval_status"].status is ApprovalStatus.APPROVED
    assert result["final_report"] is not None


def test_state_graph_routes_research_findings_state_to_writer() -> None:
    workflow = create_research_workflow(
        SupervisorAgent(configure_logging=False),  # type: ignore[arg-type]
        FakeResearcher(),  # type: ignore[arg-type]
        WriterAgent(configure_logging=False),
        approval_handler=lambda _report: ApprovalResponse(
            status=ApprovalStatus.APPROVED, reviewer_id="reviewer-1"
        ),
    )
    findings = ResearchFindings(
        summary="Existing findings.", key_findings=["Finding"], confidence=1.0
    )

    result = workflow.invoke(
        {"user_query": "Write this up", "research_findings": findings}
    )

    assert result["report"] is not None
    assert result["final_report"] is not None


def test_interrupt_approval_resumes_to_end_after_approve() -> None:
    workflow = create_research_workflow(
        SupervisorAgent(configure_logging=False),  # type: ignore[arg-type]
        FakeResearcher(),  # type: ignore[arg-type]
        WriterAgent(configure_logging=False),
        checkpointer=MemorySaver(),
    )
    config = {"configurable": {"thread_id": "approval-thread"}}

    paused = workflow.invoke({"user_query": "Approve this report"}, config)
    assert paused["__interrupt__"][0].value["options"] == [
        "APPROVE",
        "REJECT",
        "REQUEST_CHANGES",
    ]

    result = workflow.invoke(
        Command(resume={"decision": "APPROVE", "reviewer_id": "manager-1"}), config
    )

    assert result["approval_decision"] == "APPROVE"
    assert result["final_report"] is not None


def test_request_changes_routes_back_to_writer() -> None:
    workflow = create_research_workflow(
        SupervisorAgent(configure_logging=False),  # type: ignore[arg-type]
        FakeResearcher(),  # type: ignore[arg-type]
        WriterAgent(configure_logging=False),
        checkpointer=MemorySaver(),
    )
    config = {"configurable": {"thread_id": "changes-thread"}}

    workflow.invoke({"user_query": "Request changes"}, config)
    paused = workflow.invoke(
        Command(
            resume={
                "decision": "REQUEST_CHANGES",
                "reviewer_id": "manager-1",
                "comments": "Add pricing detail.",
            }
        ),
        config,
    )

    assert paused["__interrupt__"][0].value["type"] == "human_approval"
    result = workflow.invoke(
        Command(resume={"decision": "APPROVE", "reviewer_id": "manager-1"}), config
    )
    assert "Add pricing detail." in result["final_report"].sections["Risk Assessment"]


def test_rejection_terminates_without_delivery() -> None:
    assert ResearchWorkflow.route_after_approval({"approval_decision": "REJECT"}) == "end"
