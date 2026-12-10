"""Supervisor Agent for planning and routing the research workflow."""

from __future__ import annotations

import logging
from typing import Any, Literal, Protocol

from langchain_openai import ChatOpenAI
from pydantic import SecretStr

from research_assistant.config.settings import get_settings
from research_assistant.logger import get_logger, log_event

from .supervisor_schemas import ResearchTool, SupervisorInput, SupervisorOutput

LOGGER = get_logger("agents.supervisor")
QueryType = Literal["competitor", "sales", "market", "mixed"]
_ROUTING_MATRIX: dict[QueryType, list[ResearchTool]] = {
    "competitor": ["competitor_analysis_tool", "web_research"],
    "sales": ["sql", "sales_analysis_tool"],
    "market": ["web_research", "knowledge_base"],
    "mixed": ["web_research", "competitor_analysis_tool", "sql", "knowledge_base"],
}


class SupervisorPlanner(Protocol):
    """Interface for an optional model-backed routing planner."""

    def plan(self, request: SupervisorInput) -> SupervisorOutput:
        """Return a validated routing decision."""


class OpenAISupervisorPlanner:
    """Generate a structured routing decision with an OpenAI model."""

    def __init__(self, model: str | None = None, api_key: str | None = None) -> None:
        settings = get_settings()
        resolved_key = api_key or settings.openai_api_key.get_secret_value()
        client = ChatOpenAI(
            model=model or settings.openai_model,
            temperature=0,
            api_key=SecretStr(resolved_key),
        )
        self._structured_client = client.with_structured_output(SupervisorOutput)

    def plan(self, request: SupervisorInput) -> SupervisorOutput:
        prompt = (
            "You are the supervisor of a research workflow. Understand the request, "
            "create a concise task_plan, select required_tools, and route to exactly one "
            "next agent. Use these research routes: competitor queries use "
            "competitor_analysis_tool and web_research; sales queries use sql and "
            "sales_analysis_tool; market queries use web_research and knowledge_base; "
            "mixed queries use web_research, competitor_analysis_tool, sql, and "
            "knowledge_base. "
            "Route new research questions to researcher, completed research to writer, "
            "draft reports requiring review to approval, and completed approved work to end. "
            "Return only the requested structured output.\n\n"
            f"Workflow request:\n{request.model_dump_json()}"
        )
        result = self._structured_client.invoke(prompt)
        return SupervisorOutput.model_validate(result)


class SupervisorAgent:
    """Understand requests, create a plan, and select the next workflow agent."""

    def __init__(
        self,
        planner: SupervisorPlanner | None = None,
        *,
        configure_logging: bool = True,
    ) -> None:
        self.planner = planner
        if configure_logging:
            LOGGER.setLevel(logging.INFO)

    def run(self, request: SupervisorInput | dict[str, Any]) -> SupervisorOutput:
        """Return a Pydantic-validated plan and routing decision."""
        validated = (
            request
            if isinstance(request, SupervisorInput)
            else SupervisorInput.model_validate(request)
        )
        log_event(LOGGER, "agent.execution.started", agent="supervisor")
        if self.planner is not None:
            output = SupervisorOutput.model_validate(self.planner.plan(validated))
        else:
            output = self._rule_based_plan(validated)
        query_type = classify_query(validated.query)
        if not validated.research_complete:
            output = output.model_copy(
                update={
                    "next_agent": "researcher",
                    "required_tools": required_tools_for_query(validated.query),
                }
            )
        log_event(
            LOGGER,
            "routing.decision",
            agent="supervisor",
            query_type=query_type,
            task_plan=output.task_plan,
            required_tools=output.required_tools,
            next_agent=output.next_agent,
        )
        return output

    @staticmethod
    def _rule_based_plan(request: SupervisorInput) -> SupervisorOutput:
        if not request.research_complete:
            query_type = classify_query(request.query)
            required_tools = _ROUTING_MATRIX[query_type].copy()
            return SupervisorOutput(
                next_agent="researcher",
                task_plan=[_tool_task(tool) for tool in required_tools],
                required_tools=required_tools,
                rationale=f"The {query_type} request requires targeted research evidence.",
            )
        if not request.report_ready:
            return SupervisorOutput(
                next_agent="writer",
                task_plan=[
                    "Review the collected research findings.",
                    "Generate the executive report in Markdown.",
                ],
                rationale="Research is complete and must be converted into a report.",
            )
        if not request.approval_complete:
            return SupervisorOutput(
                next_agent="approval",
                task_plan=["Submit the executive report for human review."],
                rationale="The report is ready for approval.",
            )
        return SupervisorOutput(
            next_agent="end",
            task_plan=["Deliver the approved executive report."],
            rationale="The workflow is complete.",
        )


def classify_query(query: str) -> QueryType:
    """Classify a query into the routing matrix using deterministic business intent."""
    normalized = " ".join(query.casefold().split())
    competitor = any(
        term in normalized
        for term in ("competitor", "competition", "competitive", "rival")
    )
    sales = any(
        term in normalized
        for term in ("sales", "revenue", "quarter", "pipeline", "business performance")
    )
    market = any(
        term in normalized
        for term in ("market", "industry", "demand", "adoption", "outlook")
    )
    if sum((competitor, sales, market)) > 1 or any(
        term in normalized for term in ("mixed analysis", "combined analysis", "comprehensive")
    ):
        return "mixed"
    if competitor:
        return "competitor"
    if sales:
        return "sales"
    return "market"


def required_tools_for_query(query: str) -> list[ResearchTool]:
    """Return the exact ordered tools required for a query."""
    return _ROUTING_MATRIX[classify_query(query)].copy()


def _tool_task(tool: ResearchTool) -> str:
    return {
        "web_research": "Collect current external evidence with web research.",
        "knowledge_base": "Retrieve relevant internal knowledge-base evidence.",
        "competitor_analysis_tool": "Analyze structured competitor and pricing data.",
        "sql": "Query relevant structured business data with validated SQL.",
        "sales_analysis_tool": "Analyze sales performance and revenue trends.",
    }[tool]


__all__ = [
    "OpenAISupervisorPlanner",
    "SupervisorAgent",
    "SupervisorPlanner",
    "classify_query",
    "required_tools_for_query",
]
