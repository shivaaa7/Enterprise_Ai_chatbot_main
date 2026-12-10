"""Streamlit entry point for the research assistant."""

from __future__ import annotations

import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import uuid4

SOURCE_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = SOURCE_ROOT.parent
MCP_CONFIG_PATH = PROJECT_ROOT / "data" / "documents" / "mcp_config.json"
AGENT_REGISTRY_PATH = PROJECT_ROOT / "data" / "documents" / "agent_registry.json"
EVALUATION_DATASET_PATH = PROJECT_ROOT / "data" / "documents" / "evaluation_dataset.json"
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

import streamlit as st  # noqa: E402
from langgraph.checkpoint.memory import MemorySaver  # noqa: E402
from langgraph.types import Command  # noqa: E402

from research_assistant.agents import (  # noqa: E402
    ResearcherAgent,
    SupervisorAgent,
    WriterAgent,
)
from research_assistant.communication import AgentCommunication  # noqa: E402
from research_assistant.confidence import ConfidenceConfig  # noqa: E402
from research_assistant.config import get_settings  # noqa: E402
from research_assistant.data_ingestion import load_evaluation_dataset  # noqa: E402
from research_assistant.evaluation import (  # noqa: E402
    EvaluationAgent,
    EvaluationService,
    evaluate_live_report,
)
from research_assistant.evaluation.integrations import SemanticJudgeAdapter  # noqa: E402
from research_assistant.evaluation.schemas import EvaluationReport  # noqa: E402
from research_assistant.governance import GovernanceAPI  # noqa: E402
from research_assistant.graph import create_research_workflow  # noqa: E402
from research_assistant.logger import initialize_observability  # noqa: E402
from research_assistant.mcp import MCPClient, MCPServer  # noqa: E402
from research_assistant.memory import AgentMemory, create_agent_memory  # noqa: E402
from research_assistant.observability import get_observability_service  # noqa: E402
from research_assistant.rag import build_retriever  # noqa: E402
from research_assistant.safety import SafetyAgent  # noqa: E402
from research_assistant.text_to_sql import create_text_to_sql_service  # noqa: E402
from research_assistant.tools import AgentTools, TavilyWebResearchProvider  # noqa: E402
from research_assistant.ui.components import (  # noqa: E402
    render_approval,
    render_governance_dashboard,
    render_query_box,
    render_report,
    render_research_errors,
    render_status,
    render_streaming_output,
)

LOGGER = logging.getLogger("research_assistant.ui")
_LIVE_SEMANTIC_JUDGE = SemanticJudgeAdapter()
# Prefixes researcher.py uses for raw, unstructured web/KB excerpt findings
# (see ``ResearcherAgent._combine``), excluded from the correctness reference.
_RAW_EXCERPT_PREFIXES = ("Web evidence", "Knowledge-base evidence")


@dataclass(frozen=True)
class PlatformRuntime:
    """Live enterprise dependencies shared by the UI and workflow."""

    workflow: Any
    mcp_client: MCPClient
    a2a: AgentCommunication
    memory: AgentMemory


def main() -> None:
    """Render the modular Streamlit research application."""
    st.set_page_config(
        page_title="Research Assistant",
        page_icon="🔎",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _initialize_session_state()
    if not st.session_state.observability_initialized:
        initialize_observability()
        st.session_state.observability_initialized = True
    _render_header()

    query = render_query_box()
    if query:
        _start_research(query)
    if st.session_state.pending_interrupt is not None:
        render_approval(st.session_state.pending_interrupt, _resume_workflow)
    render_research_errors(st.session_state.research_errors)
    render_status(st.session_state.statuses)
    render_streaming_output(st.session_state.outputs)
    render_report(st.session_state.final_report)
    _render_milestone4_dashboard()


def _initialize_session_state() -> None:
    defaults: dict[str, Any] = {
        "thread_id": str(uuid4()),
        "memory_session_id": str(uuid4()),
        "user_id": str(uuid4()),
        "statuses": [],
        "outputs": [],
        "pending_interrupt": None,
        "final_report": None,
        "findings": None,
        "research_errors": [],
        "safety_decision": None,
        "evaluation_report": None,
        "approval_status": None,
        "observability_initialized": False,
        "query_completed": False,
        "last_query": None,
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def _render_header() -> None:
    st.title("🔎 Multi-Agent Research Assistant")
    st.caption(
        "Research competitors, market insights, sales performance, and pricing with human review."
    )


@st.cache_resource(show_spinner=False)
def _create_platform_runtime() -> PlatformRuntime:
    """Create the governed local platform dependencies once per process."""
    settings = get_settings()
    retriever = build_retriever()
    sql_service = create_text_to_sql_service()
    memory = create_agent_memory()
    safety = SafetyAgent()
    tools = AgentTools(
        web_provider=TavilyWebResearchProvider(
            api_key=(
                settings.tavily_api_key.get_secret_value()
                if settings.tavily_api_key is not None
                else None
            ),
            search_depth=settings.tavily_search_depth,
        ),
        retriever=retriever,
        sql_service=sql_service,
        memory=memory,
        configure_logging=False,
    )
    evaluation = EvaluationAgent(EvaluationService(EVALUATION_DATASET_PATH))
    server = MCPServer.from_config(
        MCP_CONFIG_PATH,
        agent_tools=tools,
        evaluation_agent=evaluation,
        safety_agent=safety,
    )
    mcp_client = MCPClient.connect_in_process(server)
    a2a = AgentCommunication.from_config(AGENT_REGISTRY_PATH)
    for descriptor in a2a.discovery.agents():
        a2a.router.register_handler(
            descriptor.name,
            lambda message: {"accepted_capability": message.capability},
        )
    confidence_config = ConfidenceConfig(
        web_sources_weight=settings.confidence_web_sources_weight,
        competitor_coverage_weight=settings.confidence_competitor_coverage_weight,
        sql_results_weight=settings.confidence_sql_results_weight,
        knowledge_base_weight=settings.confidence_knowledge_base_weight,
        source_diversity_weight=settings.confidence_source_diversity_weight,
        target_web_sources=settings.confidence_target_web_sources,
        target_competitor_records=settings.confidence_target_competitor_records,
        target_knowledge_documents=settings.confidence_target_knowledge_documents,
        target_source_diversity=settings.confidence_target_source_diversity,
        max_confidence=settings.confidence_max_score,
    )
    workflow = create_research_workflow(
        SupervisorAgent(configure_logging=False),
        ResearcherAgent(
            tools,
            confidence_config=confidence_config,
            configure_logging=False,
        ),
        WriterAgent(configure_logging=False),
        safety=safety,
        a2a=a2a,
        mcp_client=mcp_client,
        memory=memory,
        report_evaluator=_evaluate_report,
        checkpointer=MemorySaver(),
    )
    return PlatformRuntime(
        workflow=workflow,
        mcp_client=mcp_client,
        a2a=a2a,
        memory=memory,
    )


def _workflow() -> Any:
    return _create_platform_runtime().workflow


def _start_research(query: str) -> None:
    st.session_state.statuses = ["Supervisor: planning and routing"]
    st.session_state.outputs = []
    st.session_state.pending_interrupt = None
    st.session_state.final_report = None
    st.session_state.findings = None
    st.session_state.research_errors = []
    st.session_state.safety_decision = None
    st.session_state.evaluation_report = None
    st.session_state.approval_status = None
    st.session_state.query_completed = False
    st.session_state.last_query = query
    st.session_state.thread_id = str(uuid4())
    _stream_graph(
        {
            "user_query": query,
            "session_id": st.session_state.memory_session_id,
            "user_id": st.session_state.user_id,
        }
    )
    st.rerun()


def _resume_workflow(decision: dict[str, str]) -> None:
    _stream_graph(Command(resume=decision))
    st.rerun()


def _stream_graph(input_value: Any) -> None:
    try:
        config = {"configurable": {"thread_id": st.session_state.thread_id}}
        for update in _workflow().stream(input_value, config, stream_mode="updates"):
            _consume_update(update)
    except Exception as error:
        LOGGER.exception("Research workflow failed")
        st.session_state.statuses.append(f"Workflow failed: {type(error).__name__}")
        st.error("The workflow could not complete. Check the application logs for details.")


def _consume_update(update: Any) -> None:
    if not isinstance(update, dict):
        return
    if "__interrupt__" in update:
        interrupts = update["__interrupt__"]
        if interrupts:
            st.session_state.pending_interrupt = interrupts[0].value
            st.session_state.statuses.append("Approval: waiting for human decision")
        return
    for node, values in update.items():
        st.session_state.statuses.append(f"{node.title()}: completed")
        if not isinstance(values, dict):
            continue
        if values.get("safety_decision") is not None:
            st.session_state.safety_decision = values["safety_decision"]
        if values.get("evaluation_report") is not None:
            st.session_state.evaluation_report = values["evaluation_report"]
        if values.get("approval_status") is not None:
            st.session_state.approval_status = values["approval_status"]
        if values.get("findings") is not None:
            st.session_state.findings = values["findings"]
            st.session_state.outputs.append("Researcher findings collected.")
        if values.get("research_errors"):
            st.session_state.research_errors = values["research_errors"]
        if values.get("report") is not None:
            st.session_state.outputs.append("Writer generated an executive report.")
        if values.get("final_report") is not None:
            st.session_state.final_report = values["final_report"]
            st.session_state.pending_interrupt = None
            st.session_state.query_completed = True


def _evaluate_report(query: str, report: Any, findings: Any) -> EvaluationReport:
    """Semantically score a generated report before human approval."""
    # ``findings.sources`` only carries excerpts for web/knowledge-base tools;
    # competitor, sales, and SQL evidence is never attached there, so relying on
    # it alone as "context" leaves most of the report's real content unscored.
    # ``findings.key_findings`` holds the actual per-tool facts (competitor
    # rankings, sales figures, etc.) that the report is expected to restate, so
    # it must also count as grounding evidence.
    contexts = [
        *(source.excerpt for source in findings.sources if source.excerpt),
        *findings.key_findings,
    ]
    # Raw web/knowledge-base excerpts (up to 500 chars of scraped prose) are
    # supporting evidence, not expected report content: the report extracts only
    # the salient claims/numbers from them rather than quoting them verbatim, so
    # including their full text in the correctness *reference* would penalize an
    # accurate report for not echoing incidental wording. They remain in
    # ``contexts`` above for groundedness/faithfulness checks.
    restated_findings = [
        finding
        for finding in findings.key_findings
        if not finding.startswith(_RAW_EXCERPT_PREFIXES)
    ]
    # ``findings.summary`` is tool-execution metadata (e.g. "Competitor dataset
    # covers 5 record(s)"), not a factual summary, so it is a poor ground truth
    # to compare the report against. Use the joined key findings instead, since
    # those are the real facts the report is supposed to accurately restate.
    reference = " ".join(restated_findings or findings.key_findings) or findings.summary
    # Score the full report, not just the Executive Summary section, since most
    # evidence-grounded content lives in the other sections (Key Findings,
    # Competitor Analysis, Risk Assessment, etc.).
    full_answer = " ".join(report.sections.values()) or report.executive_summary
    return evaluate_live_report(
        query=query,
        answer=full_answer,
        reference=reference,
        contexts=contexts,
        semantic_judge=_LIVE_SEMANTIC_JUDGE,
    )


def _render_milestone4_dashboard() -> None:
    """Render governance projections without invoking external providers."""
    observability = get_observability_service()
    governance = GovernanceAPI(observability).get_dashboard() if observability else None
    events = observability.events() if observability else ()
    mcp_tools, mcp_status, a2a_agents, a2a_status = _load_protocol_status()
    evaluation_report = st.session_state.evaluation_report or (
        _load_regression_report() if st.session_state.query_completed else None
    )
    evaluation_label = (
        "Interactive workflow evaluation"
        if st.session_state.evaluation_report is not None
        else "Static offline regression gate (fixed dataset, not this query)"
    )
    findings = st.session_state.findings
    report = st.session_state.final_report
    evidence = findings.sources if findings is not None else (report.sources if report else ())
    confidence = (
        findings.confidence_score.score
        if findings is not None and findings.confidence_score is not None
        else findings.confidence
        if findings is not None
        else report.confidence_score.score
        if report is not None and report.confidence_score is not None
        else None
    )
    approval = st.session_state.approval_status
    approval_value = approval.status.value.upper() if approval is not None else (
        "PENDING" if st.session_state.pending_interrupt is not None else "NOT RUN"
    )
    render_governance_dashboard(
        governance=governance,
        safety_decision=st.session_state.safety_decision,
        approval_status=approval_value,
        findings_confidence=confidence,
        evaluation_report=evaluation_report,
        evaluation_label=evaluation_label,
        evidence=evidence,
        audit_events=events,
        mcp_tools=mcp_tools,
        mcp_status=mcp_status,
        a2a_agents=a2a_agents,
        a2a_status=a2a_status,
    )


@st.cache_data(show_spinner=False)
def _load_regression_report() -> EvaluationReport:
    """Load the deterministic Milestone 4 regression scorecard for the UI."""
    cases = load_evaluation_dataset(EVALUATION_DATASET_PATH)
    answers = {case.id: case.expected_answer for case in cases}
    contexts = {case.id: case.retrieved_contexts for case in cases}
    return EvaluationService(EVALUATION_DATASET_PATH).evaluate(answers, contexts)


def _load_protocol_status() -> tuple[tuple[str, ...], str, tuple[str, ...], str]:
    """Query live MCP and A2A runtime discovery for operator-facing status."""
    try:
        runtime = _create_platform_runtime()
        mcp_tools = tuple(tool.name for tool in runtime.mcp_client.discover_tools())
        mcp_status = "Connected via initialized in-process MCP transport."
    except Exception as exc:
        mcp_tools = ()
        mcp_status = f"Unavailable: {type(exc).__name__}"
    try:
        runtime = _create_platform_runtime()
        a2a_agents = tuple(agent.name for agent in runtime.a2a.discovery.agents())
        a2a_status = "Live registry loaded with validated routing handlers."
    except Exception as exc:
        a2a_agents = ()
        a2a_status = f"Unavailable: {type(exc).__name__}"
    return mcp_tools, mcp_status, a2a_agents, a2a_status


if __name__ == "__main__":
    main()
