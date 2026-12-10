"""Researcher Agent that combines web, enterprise, and sales evidence."""

from __future__ import annotations

import logging
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

from langchain_core.documents import Document

from research_assistant.confidence import ConfidenceConfig, calculate_confidence
from research_assistant.logger import get_logger, log_event
from research_assistant.models import ResearchFindings, SourceReference, SourceType
from research_assistant.sales_analysis import is_sales_intent
from research_assistant.tools import AgentTools
from research_assistant.tools.schemas import (
    CompetitorAnalysisToolOutput,
    KnowledgeBaseOutput,
    SalesAnalysisToolOutput,
    SQLToolOutput,
    WebResearchOutput,
)
from research_assistant.vectorstore import deduplicate_documents

from .schemas import ResearcherInput, ResearcherOutput
from .supervisor_schemas import ResearchTool

LOGGER = get_logger("agents.researcher")
_EXTERNAL_RESEARCH_TOPICS = (
    "competitor",
    "competitor analysis",
    "competitor intelligence",
    "market trend",
    "industry trend",
    "ai market",
    "artificial intelligence market",
)
_ALL_RESEARCH_TOOLS: tuple[ResearchTool, ...] = (
    "web_research",
    "knowledge_base",
    "competitor_analysis_tool",
    "sql",
    "sales_analysis_tool",
)


class ResearcherAgent:
    """Collect and combine evidence using the three research tools.

    The agent deliberately orchestrates deterministic tool calls rather than
    asking an LLM to decide which evidence sources to omit. This makes every
    research request auditable and suitable for use as a LangGraph node.
    """

    def __init__(
        self,
        tools: AgentTools,
        *,
        confidence_config: ConfidenceConfig | None = None,
        configure_logging: bool = True,
    ) -> None:
        self.tools = tools
        self.confidence_config = confidence_config or ConfidenceConfig()
        if configure_logging:
            LOGGER.setLevel(logging.INFO)

    def run(self, request: ResearcherInput | dict[str, Any]) -> ResearcherOutput:
        """Run web search, RAG retrieval, and Text-to-SQL for one question."""
        validated = (
            request
            if isinstance(request, ResearcherInput)
            else ResearcherInput.model_validate(request)
        )
        selected_tools = _selected_tools(validated)
        log_event(
            LOGGER,
            "agent.execution.started",
            agent="researcher",
            required_tools=selected_tools,
        )

        completed: list[str] = []
        errors: list[str] = []
        web_output: list[WebResearchOutput] | None = None
        knowledge_output: KnowledgeBaseOutput | None = None
        sql_output: SQLToolOutput | None = None
        competitor_output: CompetitorAnalysisToolOutput | None = None
        sales_output: SalesAnalysisToolOutput | None = None

        for tool_name in selected_tools:
            if tool_name == "web_research":
                web_output = self._run_source(
                    tool_name,
                    lambda: [
                        WebResearchOutput.model_validate(item)
                        for item in self.tools.web_research.invoke(
                            {
                                "query": build_external_research_query(validated.query),
                                "max_results": validated.web_result_limit,
                            }
                        )
                    ],
                    completed,
                    errors,
                )
            elif tool_name == "knowledge_base":
                knowledge_output = self._run_source(
                    tool_name,
                    lambda: KnowledgeBaseOutput.model_validate(
                        self.tools.knowledge_base.invoke(
                            {
                                "query": validated.query,
                                "limit": validated.knowledge_base_limit,
                            }
                        )
                    ),
                    completed,
                    errors,
                )
            elif tool_name == "competitor_analysis_tool":
                competitor_output = self._run_source(
                    tool_name,
                    lambda: CompetitorAnalysisToolOutput.model_validate(
                        self.tools.competitor_analysis_tool.invoke(
                            {"query": validated.query}
                        )
                    ),
                    completed,
                    errors,
                )
            elif tool_name == "sql":
                sql_output = self._run_source(
                    tool_name,
                    lambda: SQLToolOutput.model_validate(
                        self.tools.sql.invoke(
                            {
                                "question": (
                                    "Find relevant structured data for: "
                                    f"{validated.query}"
                                )
                            }
                        )
                    ),
                    completed,
                    errors,
                )
            elif tool_name == "sales_analysis_tool":
                if sql_output is not None and sql_output.sales_analysis is not None:
                    sales_output = sql_output.sales_analysis
                    completed.append(tool_name)
                else:
                    sales_output = self._run_source(
                        tool_name,
                        lambda: SalesAnalysisToolOutput.model_validate(
                            self.tools.sales_analysis_tool.invoke(
                                {"question": validated.query}
                            )
                        ),
                        completed,
                        errors,
                    )

        findings = self._combine(
            validated,
            web_output=web_output,
            knowledge_output=knowledge_output,
            sql_output=sql_output,
            competitor_output=competitor_output,
            sales_output=sales_output,
            confidence_config=self.confidence_config,
        )
        output = ResearcherOutput(
            findings=findings,
            web_research=web_output,
            knowledge_base=knowledge_output,
            sql=sql_output,
            competitor_analysis=(competitor_output.analyses if competitor_output else []),
            sales_analysis=(
                sales_output.analyses
                if sales_output
                else sql_output.sales_analysis.analyses
                if sql_output and sql_output.sales_analysis
                else []
            ),
            completed_tools=completed,
            errors=errors,
            required_tools=selected_tools,
        )
        log_event(
            LOGGER,
            "agent.execution.completed",
            agent="researcher",
            required_tools=selected_tools,
            completed_tools=completed,
            skipped_tools=[tool for tool in _ALL_RESEARCH_TOOLS if tool not in selected_tools],
            error_count=len(errors),
        )
        return output

    @staticmethod
    def _run_source(
        name: str,
        operation: Callable[[], Any],
        completed: list[str],
        errors: list[str],
    ) -> Any:
        try:
            result = operation()
        except Exception as error:
            errors.append(f"{name}: {type(error).__name__}: source execution failed")
            log_event(
                LOGGER,
                "agent.source_failed",
                agent="researcher",
                source=name,
                error_type=type(error).__name__,
            )
            return None
        completed.append(name)
        return result

    @staticmethod
    def _combine(
        request: ResearcherInput,
        *,
        web_output: list[WebResearchOutput] | None,
        knowledge_output: KnowledgeBaseOutput | None,
        sql_output: SQLToolOutput | None,
        competitor_output: CompetitorAnalysisToolOutput | None,
        sales_output: SalesAnalysisToolOutput | None,
        confidence_config: ConfidenceConfig,
    ) -> ResearchFindings:
        sources: list[SourceReference] = []
        key_findings: list[str] = []
        summary_parts: list[str] = []
        resolved_sales_output = sales_output or (
            sql_output.sales_analysis if sql_output is not None else None
        )

        if web_output is not None:
            if web_output:
                summary_parts.append(
                    "Web research: "
                    + " ".join(source.summary[:500] for source in web_output)
                )
            for source in web_output:
                sources.append(
                    SourceReference(
                        source=source.source,
                        title=source.title,
                        locator=source.url,
                        excerpt=source.summary[:2_000],
                        source_type=SourceType.WEB,
                        file_name=source.source,
                    )
                )
                key_findings.append(
                    f"Web evidence [{source.title}]({source.url}): "
                    f"{source.summary[:500]}"
                )

        if knowledge_output is not None:
            summary_parts.append(
                "Knowledge base: "
                + " ".join(document.content[:500] for document in knowledge_output.documents)
            )
            for document in knowledge_output.documents:
                sources.append(
                    document.source.model_copy(
                        update={"excerpt": document.content[:2_000]}
                    )
                )
                key_findings.append(f"Knowledge-base evidence: {document.content[:500]}")

        if sql_output is not None:
            result = sql_output.result.result
            summary_parts.append(
                f"Sales database returned {result.row_count} row(s) using the generated query."
            )
            key_findings.append(
                f"Sales database: {result.row_count} matching row(s) were returned."
            )

        competitor_analysis = competitor_output.analyses if competitor_output else []
        if competitor_analysis:
            top_by_share = sorted(
                competitor_analysis,
                key=lambda item: item.market_share,
                reverse=True,
            )[:5]
            top_by_revenue = sorted(
                competitor_analysis,
                key=lambda item: item.annual_revenue_million,
                reverse=True,
            )[:5]
            major_threats = [
                item
                for item in competitor_analysis
                if item.threat_level in {"critical", "high"}
            ][:5]
            summary_parts.append(
                f"Competitor dataset covers {len(competitor_analysis)} record(s); "
                "executive findings retain only the highest-ranked competitors."
            )
            key_findings.extend(
                (
                    "Top competitors by market share: "
                    + ", ".join(
                        f"{item.competitor_name} ({item.market_share:.2f}%)"
                        for item in top_by_share
                    ),
                    "Top competitors by annual revenue: "
                    + ", ".join(
                        f"{item.competitor_name} (${item.annual_revenue_million:.0f}M)"
                        for item in top_by_revenue
                    ),
                )
            )
            if major_threats:
                key_findings.append(
                    "Major competitive threats: "
                    + "; ".join(
                        f"{item.competitor_name} ({item.threat_level}: "
                        f"{item.threat_rationale})"
                        for item in major_threats
                    )
                )

        sales_analysis = resolved_sales_output.analyses if resolved_sales_output else []
        if resolved_sales_output is not None:
            summary_parts.append(
                f"Quarterly sales comparison generated for {len(sales_analysis)} quarter(s)."
            )
            if resolved_sales_output.best_quarter:
                key_findings.append(
                    f"Best quarter by revenue: {resolved_sales_output.best_quarter}."
                )
            key_findings.append(resolved_sales_output.revenue_trend)
            if resolved_sales_output.top_products:
                key_findings.append(
                    "Top products associated with leading revenue contributors: "
                    + ", ".join(resolved_sales_output.top_products)
                    + "."
                )
            for sales_item in sales_analysis:
                key_findings.append(
                    f"{sales_item.quarter}: revenue ${sales_item.revenue:,.2f}M, "
                    f"growth {sales_item.growth_rate:.2f}%. "
                    + " ".join(sales_item.key_insights)
                )

        if not key_findings:
            key_findings.append("No evidence was returned by the configured research tools.")
        key_findings = _deduplicate_texts(key_findings)
        sources = _deduplicate_sources(sources)
        summary = " ".join(_deduplicate_texts(summary_parts)) or (
            f"No research evidence was found for: {request.query}"
        )
        web_source_count = len(web_output or [])
        knowledge_document_count = len(knowledge_output.documents) if knowledge_output else 0
        sql_row_count = (
            sum(result.row_count for result in resolved_sales_output.sql_results)
            if resolved_sales_output is not None
            else sql_output.result.result.row_count
            if sql_output is not None
            else 0
        )
        source_identifiers = [
            *(f"web:{source.source}" for source in (web_output or [])),
            *(
                f"knowledge:{document.source.source}"
                for document in (knowledge_output.documents if knowledge_output else [])
            ),
            *(["competitor:structured-data"] if competitor_analysis else []),
            *(["sql:structured-data"] if sql_row_count else []),
        ]
        confidence_score = calculate_confidence(
            web_sources_found=web_source_count,
            competitor_records_found=len(competitor_analysis),
            sql_rows_found=sql_row_count,
            knowledge_documents_found=knowledge_document_count,
            source_identifiers=source_identifiers,
            config=confidence_config,
        )
        return ResearchFindings(
            request_id=request.request_id,
            summary=summary[:20_000],
            key_findings=key_findings,
            sources=sources,
            sql_results=(
                resolved_sales_output.sql_results
                if resolved_sales_output is not None
                else [sql_output.result.result]
                if sql_output is not None
                else []
            ),
            competitor_analysis=competitor_analysis,
            sales_analysis=sales_analysis,
            total_revenue=(
                resolved_sales_output.total_revenue
                or round(sum(item.revenue for item in sales_analysis), 2)
                if resolved_sales_output
                else None
            ),
            best_performing_quarter=(
                resolved_sales_output.best_quarter if resolved_sales_output else None
            ),
            top_products=(
                resolved_sales_output.product_performance
                if resolved_sales_output
                else []
            ),
            confidence=confidence_score.score,
            confidence_score=confidence_score,
        )


def _selected_tools(request: ResearcherInput) -> list[ResearchTool]:
    if request.required_tools is not None:
        return list(dict.fromkeys(request.required_tools))
    legacy_tools: list[ResearchTool] = [
        "web_research",
        "knowledge_base",
        "competitor_analysis_tool",
    ]
    legacy_tools.append("sales_analysis_tool" if is_sales_intent(request.query) else "sql")
    return legacy_tools


def _deduplicate_texts(values: list[str]) -> list[str]:
    if not values:
        return []
    unique = deduplicate_documents(
        [Document(page_content=value) for value in values],
        limit=len(values),
    )
    return [document.page_content for document in unique]


def _deduplicate_sources(sources: list[SourceReference]) -> list[SourceReference]:
    if not sources:
        return []
    evidence = [
        Document(
            page_content=source.excerpt or source.locator or source.source,
            metadata={"source_index": index},
        )
        for index, source in enumerate(sources)
    ]
    unique = deduplicate_documents(evidence, limit=len(evidence))
    return [sources[int(document.metadata["source_index"])] for document in unique]


def requires_external_research(query: str) -> bool:
    """Return whether a query explicitly requests current external market evidence."""
    normalized = " ".join(query.casefold().split())
    return any(topic in normalized for topic in _EXTERNAL_RESEARCH_TOPICS)


def build_external_research_query(query: str) -> str:
    """Expand market and competitor requests into current Tavily search queries."""
    if not requires_external_research(query):
        return query
    return f"{query} latest external research sources {datetime.now(UTC).year}"


__all__ = [
    "ResearcherAgent",
    "build_external_research_query",
    "requires_external_research",
]
