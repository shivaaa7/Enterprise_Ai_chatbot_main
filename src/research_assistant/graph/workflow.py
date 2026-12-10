"""LangGraph StateGraph for the multi-agent research workflow."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from research_assistant.agents import (
    ResearcherAgent,
    SupervisorAgent,
    SupervisorInput,
    WriterAgent,
    WriterInput,
)
from research_assistant.communication import (
    AgentCommunication,
    AgentMessage,
    AgentMessageStatus,
    AgentRoutingError,
)
from research_assistant.evaluation import EvaluationAgent
from research_assistant.evaluation.schemas import EvaluationReport, EvaluationStatus
from research_assistant.logger import get_logger, log_event
from research_assistant.mcp import MCPClient, MCPClientError
from research_assistant.memory.redis_memory import AgentMemory
from research_assistant.models import (
    ApprovalResponse,
    ApprovalStatus,
    MemoryMessage,
    MemoryRecall,
    ReportMemory,
    ReportOutput,
    ResearchFindings,
)
from research_assistant.safety import SafetyAgent
from research_assistant.safety.schemas import SafetyAction, SafetyDecision

from .approval_schemas import HumanApprovalInput
from .state import ResearchState

LOGGER = get_logger("graph.workflow")
ApprovalHandler = Callable[[ReportOutput], ApprovalResponse | dict[str, Any]]
MemoryLoader = Callable[[str], MemoryRecall]
EvaluationAnswers = Callable[[ResearchState], dict[int, str]]
ReportEvaluator = Callable[[str, ReportOutput, ResearchFindings], EvaluationReport]


class ResearchWorkflow:
    """Build and expose a compiled StateGraph with injectable agent dependencies."""

    def __init__(
        self,
        supervisor: SupervisorAgent,
        researcher: ResearcherAgent,
        writer: WriterAgent,
        *,
        safety: SafetyAgent | None = None,
        evaluation: EvaluationAgent | None = None,
        evaluation_answers: EvaluationAnswers | None = None,
        report_evaluator: ReportEvaluator | None = None,
        a2a: AgentCommunication | None = None,
        mcp_client: MCPClient | None = None,
        memory: AgentMemory | None = None,
        memory_loader: MemoryLoader | None = None,
        approval_handler: ApprovalHandler | None = None,
    ) -> None:
        self.supervisor = supervisor
        self.researcher = researcher
        self.writer = writer
        self.safety = safety or SafetyAgent()
        self.evaluation = evaluation
        self.evaluation_answers = evaluation_answers
        self.report_evaluator = report_evaluator
        self.a2a = a2a
        self.mcp_client = mcp_client
        self.memory = memory
        self.memory_loader = memory_loader
        self.approval_handler = approval_handler

    def compile(self, *, checkpointer: Any | None = None) -> Any:
        """Compile the StateGraph for invocation by an application or LangGraph runtime."""
        graph = StateGraph(ResearchState)
        graph.add_node("supervisor", self.supervisor_node)
        graph.add_node("safety", self.safety_node)
        graph.add_node("memory", self.memory_node)
        graph.add_node("researcher", self.researcher_node)
        graph.add_node("writer", self.writer_node)
        graph.add_node("response_safety", self.response_safety_node)
        graph.add_node("evaluation", self.evaluation_node)
        graph.add_node("approval", self.approval_node)
        graph.add_edge(START, "safety")
        graph.add_conditional_edges(
            "safety",
            self.route_after_safety,
            {"supervisor": "supervisor", "end": END},
        )
        graph.add_conditional_edges(
            "supervisor",
            self.route_after_supervisor,
            {
                "researcher": "memory",
                "writer": "writer",
                "approval": "approval",
                "end": END,
            },
        )
        graph.add_edge("memory", "researcher")
        graph.add_conditional_edges(
            "researcher",
            self.route_after_research,
            {"writer": "writer", "end": END},
        )
        graph.add_edge("writer", "response_safety")
        graph.add_conditional_edges(
            "response_safety",
            self.route_after_response_safety,
            {"evaluation": "evaluation", "end": END},
        )
        graph.add_conditional_edges(
            "evaluation",
            self.route_after_evaluation,
            {"approval": "approval", "end": END},
        )
        graph.add_conditional_edges(
            "approval",
            self.route_after_approval,
            {"writer": "writer", "end": END},
        )
        return graph.compile(checkpointer=checkpointer)

    def supervisor_node(self, state: ResearchState) -> dict[str, Any]:
        """Create the plan and select the next workflow branch."""
        approval = state.get("approval_status")
        findings = state.get("research_findings") or state.get("findings")
        decision = self.supervisor.run(
            SupervisorInput(
                query=state["user_query"],
                research_complete=findings is not None,
                report_ready=state.get("report") is not None,
                approval_complete=(
                    approval is not None and approval.status is ApprovalStatus.APPROVED
                ),
            )
        )
        self._log(
            "routing.completed",
            next_agent=decision.next_agent,
            required_tools=decision.required_tools,
        )
        message_id = self._send_a2a(
            sender="SupervisorAgent",
            recipient="SafetyAgent",
            capability="safety",
            payload={"query": state["user_query"], "next_agent": decision.next_agent},
            state=state,
        )
        return {
            "task_plan": decision.task_plan,
            "required_tools": decision.required_tools,
            "next_agent": decision.next_agent,
            "a2a_messages": [message_id] if message_id else [],
        }

    def safety_node(self, state: ResearchState) -> dict[str, Any]:
        """Inspect the user request before retrieval or external research."""
        decision: SafetyDecision
        if self.mcp_client is not None:
            try:
                result = self.mcp_client.invoke_tool(
                    "guardrails",
                    {"operation": "inspect_input", "text": state["user_query"]},
                )
                if result.is_error or result.structured_content is None:
                    raise MCPClientError("MCP guardrails returned an error")
                decision = SafetyDecision.model_validate(result.structured_content)
            except (MCPClientError, ValueError) as exc:
                self._log("safety.mcp_failed", error=str(exc))
                decision = self.safety.inspect_input(state["user_query"])
        else:
            decision = self.safety.inspect_input(state["user_query"])
        if decision.action is SafetyAction.ALLOW and self.mcp_client is not None:
            self.mcp_client.share_context(
                state.get("session_id", "default-session"),
                {"query": state["user_query"]},
                user_id=state.get("user_id", "default-user"),
            )
        self._log("safety.completed", action=decision.action.value)
        message_id = self._send_a2a(
            sender="SafetyAgent",
            recipient="SupervisorAgent",
            capability="routing",
            payload={"action": decision.action.value},
            state=state,
        )
        return {
            "safety_decision": decision,
            "a2a_messages": [message_id] if message_id else [],
        }

    def memory_node(self, state: ResearchState) -> dict[str, Any]:
        """Load recall context before research, when a memory loader is configured."""
        context: MemoryRecall | None
        if self.memory is not None:
            session_id = state.get("session_id", "default-session")
            user_id = state.get("user_id", "default-user")
            context = self.memory.recall(
                session_id=session_id,
                user_id=user_id,
                query=state["user_query"],
            )
            self.memory.episodic.append_message(
                MemoryMessage(
                    session_id=session_id,
                    user_id=user_id,
                    role="user",
                    content=state["user_query"],
                )
            )
        else:
            context = self.memory_loader(state["user_query"]) if self.memory_loader else None
        self._log("memory.completed", context_loaded=context is not None)
        return {"memory_context": context}

    def researcher_node(self, state: ResearchState) -> dict[str, Any]:
        """Run the Researcher Agent and expose its findings and SQL results."""
        result = self.researcher.run(
            {
                "query": state["user_query"],
                "required_tools": state.get("required_tools"),
                "memory_context": state.get("memory_context"),
            }
        )
        self._log(
            "researcher.completed",
            source_count=len(result.findings.sources),
            required_tools=state.get("required_tools", []),
            completed_tools=result.completed_tools,
            error_count=len(result.errors),
        )
        if result.errors:
            self._log(
                "researcher.tool_failures",
                errors=result.errors,
            )
        has_evidence = bool(
            result.findings.sources
            or result.findings.sql_results
            or result.findings.competitor_analysis
            or result.findings.sales_analysis
        )
        research_status = "passed" if has_evidence else "failed"
        message_id = self._send_a2a(
            sender="ResearchAgent",
            recipient="WriterAgent",
            capability="writing",
            payload={"source_count": len(result.findings.sources)},
            state=state,
        )
        return {
            "findings": result.findings,
            "research_findings": result.findings,
            "research_errors": result.errors,
            "research_status": research_status,
            "sql_results": result.findings.sql_results,
            "a2a_messages": [message_id] if message_id else [],
        }

    def evaluation_node(self, state: ResearchState) -> dict[str, Any]:
        """Evaluate the generated report before allowing human approval."""
        findings = state.get("research_findings") or state.get("findings")
        generated_report = state.get("report")
        if self.report_evaluator is not None:
            if findings is None or generated_report is None:
                raise ValueError("live evaluation requires findings and a generated report")
            report = self.report_evaluator(state["user_query"], generated_report, findings)
        elif self.evaluation is not None:
            if findings is None:
                raise ValueError("evaluation requires research findings")
            answers = (
                self.evaluation_answers(state)
                if self.evaluation_answers
                else {1: findings.summary}
            )
            report = self.evaluation.run(answers)
        else:
            self._log("evaluation.skipped", reason="evaluation agent not configured")
            return {"evaluation_status": "skipped", "evaluation_report": None}
        status = "passed" if report.status is EvaluationStatus.PASSED else "failed"
        self._log("evaluation.completed", status=status, report_id=str(report.report_id))
        message_id = self._send_a2a(
            sender="EvaluationAgent",
            recipient="ApprovalAgent",
            capability="approval",
            payload={"status": status, "report_id": str(report.report_id)},
            state=state,
        )
        return {
            "evaluation_report": report,
            "evaluation_status": status,
            "a2a_messages": [message_id] if message_id else [],
        }

    def response_safety_node(self, state: ResearchState) -> dict[str, Any]:
        """Filter generated report content before evaluation and approval."""
        report = state.get("report")
        if report is None:
            raise ValueError("response safety requires a generated report")
        values = {
            "title": report.title,
            "executive_summary": report.executive_summary,
            **{f"section:{name}": content for name, content in report.sections.items()},
        }
        filtered = {name: self.safety.filter_response(value) for name, value in values.items()}
        decisions = [result.decision for result in filtered.values()]
        blocked = next(
            (decision for decision in decisions if decision.action is SafetyAction.BLOCK),
            None,
        )
        if blocked is not None:
            self._log("response_safety.completed", action=blocked.action.value)
            return {"output_safety_decision": blocked}
        redacted_report = report.model_copy(
            update={
                "title": filtered["title"].content,
                "executive_summary": filtered["executive_summary"].content,
                "sections": {
                    name: filtered[f"section:{name}"].content for name in report.sections
                },
            }
        )
        decision = next(
            (
                candidate
                for candidate in decisions
                if candidate.action is SafetyAction.ESCALATE
            ),
            decisions[0],
        )
        self._log("response_safety.completed", action=decision.action.value)
        return {"report": redacted_report, "output_safety_decision": decision}

    def writer_node(self, state: ResearchState) -> dict[str, Any]:
        """Generate the executive report from the current findings."""
        findings = state.get("research_findings") or state.get("findings")
        if findings is None:
            raise ValueError("writer requires research findings")
        previous_approval = state.get("approval_status")
        revision_comments = (
            previous_approval.comments
            if state.get("approval_decision") == "REQUEST_CHANGES" and previous_approval
            else None
        )
        result = self.writer.run(
            WriterInput(findings=findings, revision_comments=revision_comments)
        )
        self._log("writer.completed", report_id=str(result.report.report_id))
        message_id = self._send_a2a(
            sender="WriterAgent",
            recipient="ApprovalAgent",
            capability="approval",
            payload={"report_id": str(result.report.report_id)},
            state=state,
        )
        return {
            "report": result.report,
            "final_report": None,
            "approval_status": None,
            "a2a_messages": [message_id] if message_id else [],
        }

    def approval_node(self, state: ResearchState) -> dict[str, Any]:
        """Pause for human input and apply APPROVE, REJECT, or REQUEST_CHANGES."""
        report = state.get("report")
        if report is None:
            raise ValueError("approval requires a report")
        if self.approval_handler:
            approval = ApprovalResponse.model_validate(self.approval_handler(report))
            decision = "APPROVE" if approval.status is ApprovalStatus.APPROVED else "REJECT"
        else:
            resume_value = interrupt(
                {
                    "type": "human_approval",
                    "report_id": str(report.report_id),
                    "title": report.title,
                    "executive_summary": report.executive_summary,
                    "options": ["APPROVE", "REJECT", "REQUEST_CHANGES"],
                }
            )
            if isinstance(resume_value, str):
                resume_value = {"decision": resume_value}
            human_decision = HumanApprovalInput.model_validate(resume_value)
            decision = human_decision.decision
            approval = ApprovalResponse(
                status=(
                    ApprovalStatus.APPROVED
                    if decision == "APPROVE"
                    else ApprovalStatus.REJECTED
                ),
                reviewer_id=human_decision.reviewer_id,
                comments=human_decision.comments,
            )
        self._log("approval.completed", status=approval.status.value)
        approved_report = (
            report.model_copy(update={"approval": approval})
            if approval.status is ApprovalStatus.APPROVED
            else None
        )
        if approved_report is not None and self.memory is not None:
            session_id = state.get("session_id", "default-session")
            user_id = state.get("user_id", "default-user")
            content = "\n\n".join(approved_report.sections.values())
            self.memory.episodic.save_report(
                ReportMemory(
                    report_id=approved_report.report_id,
                    session_id=session_id,
                    user_id=user_id,
                    title=approved_report.title,
                    content=content,
                )
            )
            self.memory.episodic.append_message(
                MemoryMessage(
                    session_id=session_id,
                    user_id=user_id,
                    role="assistant",
                    content=approved_report.executive_summary,
                )
            )
        return {
            "approval_decision": decision,
            "approval_status": approval,
            "final_report": approved_report,
        }

    @staticmethod
    def route_after_supervisor(state: ResearchState) -> str:
        """Map the Supervisor decision to a graph branch."""
        return state.get("next_agent", "researcher")

    @staticmethod
    def route_after_safety(state: ResearchState) -> str:
        """Allow only explicitly safe requests to reach model-backed processing."""
        decision = state.get("safety_decision")
        return "supervisor" if decision and decision.action is SafetyAction.ALLOW else "end"

    @staticmethod
    def route_after_evaluation(state: ResearchState) -> str:
        """Block failed evaluations and pass successful ones to approval."""
        return "end" if state.get("evaluation_status") == "failed" else "approval"

    @staticmethod
    def route_after_research(state: ResearchState) -> str:
        """Require attributable evidence before generating an executive report."""
        return "writer" if state.get("research_status") == "passed" else "end"

    @staticmethod
    def route_after_response_safety(state: ResearchState) -> str:
        """Stop policy-blocked output before semantic evaluation or approval."""
        decision = state.get("output_safety_decision")
        return "end" if decision and decision.action is SafetyAction.BLOCK else "evaluation"

    @staticmethod
    def route_after_approval(state: ResearchState) -> str:
        """Route rejected/change-requested drafts back to Writer."""
        decision = state.get("approval_decision")
        if decision == "REQUEST_CHANGES":
            return "writer"
        return "end"

    def _send_a2a(
        self,
        *,
        sender: str,
        recipient: str,
        capability: str,
        payload: dict[str, Any],
        state: ResearchState,
    ) -> str | None:
        """Send an optional typed handoff without making A2A a hard dependency."""
        if self.a2a is None:
            return None
        message = AgentMessage(
            sender=sender,
            recipient=recipient,
            capability=capability,
            payload=payload,
        )
        try:
            response = self.a2a.send(message)
            if response.status is AgentMessageStatus.FAILED:
                raise AgentRoutingError(response.error or "A2A handler failed")
            return str(response.message_id)
        except AgentRoutingError as exc:
            self._log("a2a.message.skipped", recipient=recipient, error=str(exc))
            return None

    @staticmethod
    def _log(event: str, **fields: object) -> None:
        log_event(LOGGER, event, component="research_workflow", **fields)


def create_research_workflow(
    supervisor: SupervisorAgent,
    researcher: ResearcherAgent,
    writer: WriterAgent,
    *,
    safety: SafetyAgent | None = None,
    evaluation: EvaluationAgent | None = None,
    evaluation_answers: EvaluationAnswers | None = None,
    report_evaluator: ReportEvaluator | None = None,
    a2a: AgentCommunication | None = None,
    mcp_client: MCPClient | None = None,
    memory: AgentMemory | None = None,
    memory_loader: MemoryLoader | None = None,
    approval_handler: ApprovalHandler | None = None,
    checkpointer: Any | None = None,
) -> Any:
    """Create a compiled research StateGraph."""
    return ResearchWorkflow(
        supervisor,
        researcher,
        writer,
        safety=safety,
        evaluation=evaluation,
        evaluation_answers=evaluation_answers,
        report_evaluator=report_evaluator,
        a2a=a2a,
        mcp_client=mcp_client,
        memory=memory,
        memory_loader=memory_loader,
        approval_handler=approval_handler,
    ).compile(checkpointer=checkpointer)


__all__ = ["ResearchWorkflow", "create_research_workflow"]
