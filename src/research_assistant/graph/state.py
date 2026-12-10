"""Typed LangGraph state for the research workflow."""

from __future__ import annotations

from operator import add
from typing import Annotated, TypedDict

from research_assistant.agents.supervisor_schemas import ResearchTool
from research_assistant.evaluation.schemas import EvaluationReport
from research_assistant.models import (
    ApprovalResponse,
    MemoryRecall,
    ReportOutput,
    ResearchFindings,
    SQLResult,
)
from research_assistant.safety.schemas import SafetyDecision


class ResearchState(TypedDict, total=False):
    """State shared by supervisor, safety, research, evaluation, and approval nodes."""

    user_query: str
    session_id: str
    user_id: str
    task_plan: list[str]
    memory_context: MemoryRecall | None
    findings: ResearchFindings | None
    research_findings: ResearchFindings | None
    research_errors: list[str]
    research_status: str
    sql_results: list[SQLResult]
    report: ReportOutput | None
    approval_decision: str | None
    approval_status: ApprovalResponse | None
    final_report: ReportOutput | None
    next_agent: str
    required_tools: list[ResearchTool] | None
    safety_decision: SafetyDecision | None
    output_safety_decision: SafetyDecision | None
    evaluation_report: EvaluationReport | None
    evaluation_status: str
    a2a_messages: Annotated[list[str], add]


__all__ = ["ResearchState"]
