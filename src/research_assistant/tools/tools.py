"""LangChain tools that expose the research assistant capabilities."""

from __future__ import annotations

import json
import os
from html.parser import HTMLParser
from pathlib import Path
from typing import Literal, Protocol
from urllib.parse import urlparse
from urllib.request import Request, urlopen
from uuid import UUID, uuid4

from langchain_core.documents import Document
from langchain_core.tools import BaseTool, tool

from research_assistant.competitor_analysis import CompetitorAnalysisService
from research_assistant.logger import get_logger, log_event
from research_assistant.memory.redis_memory import AgentMemory
from research_assistant.models import (
    MemoryEntry,
    MemoryMessage,
    MemoryType,
    ReportMemory,
    ReportOutput,
    SourceReference,
    SourceType,
    TextToSQLResponse,
)
from research_assistant.sales_analysis import (
    SalesAnalysisResult,
    SalesAnalysisService,
    is_sales_intent,
)
from research_assistant.text_to_sql.service import TextToSQLService
from research_assistant.vectorstore.sqlite_store import (
    SQLiteRetriever,
    deduplicate_documents,
)

from .logging import configure_tool_logging, logged_tool
from .schemas import (
    CompetitorAnalysisInput,
    CompetitorAnalysisToolOutput,
    KnowledgeBaseDocument,
    KnowledgeBaseInput,
    KnowledgeBaseOutput,
    MemoryToolInput,
    MemoryToolOutput,
    ReportToolInput,
    ReportToolOutput,
    SalesAnalysisInput,
    SalesAnalysisToolOutput,
    SQLToolInput,
    SQLToolOutput,
    WebResearchInput,
    WebResearchOutput,
)

LOGGER = get_logger("tools.web_research")


class WebResearchProvider(Protocol):
    """Provider abstraction that makes web research deterministic in tests."""

    def search(self, query: str, max_results: int) -> list[WebResearchOutput]:
        """Search the public web and return structured sources."""

    def fetch(self, url: str) -> WebResearchOutput:
        """Fetch and extract one web page."""


class _TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.title: list[str] = []
        self.text: list[str] = []
        self._in_title = False
        self._skip = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() == "title":
            self._in_title = True
        if tag.lower() in {"script", "style", "noscript"}:
            self._skip += 1

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() == "title":
            self._in_title = False
        if tag.lower() in {"script", "style", "noscript"} and self._skip:
            self._skip -= 1

    def handle_data(self, data: str) -> None:
        if self._skip:
            return
        cleaned = " ".join(data.split())
        if not cleaned:
            return
        if self._in_title:
            self.title.append(cleaned)
        else:
            self.text.append(cleaned)


class TavilyWebResearchProvider:
    """Tavily-backed external research provider using its REST API."""

    endpoint = "https://api.tavily.com/search"

    def __init__(
        self,
        api_key: str | None = None,
        *,
        search_depth: str = "advanced",
        timeout_seconds: int = 15,
    ) -> None:
        if search_depth not in {"basic", "advanced"}:
            raise ValueError("search_depth must be 'basic' or 'advanced'")
        self.api_key = api_key or os.getenv("TAVILY_API_KEY")
        self.search_depth = search_depth
        self.timeout_seconds = timeout_seconds

    def search(self, query: str, max_results: int) -> list[WebResearchOutput]:
        if not self.api_key:
            raise RuntimeError("TAVILY_API_KEY is required for external web research")
        body = json.dumps(
            {
                "api_key": self.api_key,
                "query": query,
                "search_depth": self.search_depth,
                "max_results": max_results,
                "include_answer": False,
                "include_raw_content": False,
            }
        ).encode("utf-8")
        request = Request(
            self.endpoint,
            data=body,
            headers={
                "Content-Type": "application/json",
                "User-Agent": "research-assistant/1.0",
            },
            method="POST",
        )
        with urlopen(request, timeout=self.timeout_seconds) as response:
            payload = json.loads(response.read().decode("utf-8"))
        raw_results = payload.get("results", [])
        if not isinstance(raw_results, list):
            raise ValueError("Tavily response field 'results' must be a list")
        results: list[WebResearchOutput] = []
        seen_urls: set[str] = set()
        for item in raw_results:
            if not isinstance(item, dict):
                continue
            url = str(item.get("url", "")).strip()
            title = str(item.get("title", "")).strip()[:1_000]
            summary = str(item.get("content", "")).strip()[:10_000]
            if not url or not title or not summary or url in seen_urls:
                continue
            seen_urls.add(url)
            results.append(
                WebResearchOutput(
                    source=urlparse(url).netloc or "Tavily",
                    title=title,
                    summary=summary,
                    url=url,
                )
            )
            if len(results) == max_results:
                break
        return results

    def fetch(self, url: str) -> WebResearchOutput:
        request = Request(url, headers={"User-Agent": "research-assistant/1.0"})
        with urlopen(request, timeout=self.timeout_seconds) as response:
            html = response.read().decode("utf-8", errors="replace")
        parser = _TextExtractor()
        parser.feed(html)
        summary = " ".join(parser.text)[:10_000] or "No readable text was found."
        title = " ".join(parser.title)[:1_000] or url
        return WebResearchOutput(
            source=urlparse(url).netloc or "external-web",
            title=title,
            summary=summary,
            url=url,
        )


class AgentTools:
    """Factory-backed collection of dependency-injected LangChain tools."""

    def __init__(
        self,
        *,
        web_provider: WebResearchProvider | None = None,
        retriever: SQLiteRetriever | None = None,
        sql_service: TextToSQLService | None = None,
        competitor_analysis_service: CompetitorAnalysisService | None = None,
        sales_analysis_service: SalesAnalysisService | None = None,
        memory: AgentMemory | None = None,
        configure_logging: bool = True,
    ) -> None:
        self.web_provider = web_provider or TavilyWebResearchProvider()
        self.retriever = retriever
        self.sql_service = sql_service
        self.competitor_analysis_service = (
            competitor_analysis_service or CompetitorAnalysisService()
        )
        self.sales_analysis_service = sales_analysis_service or SalesAnalysisService()
        self.memory = memory
        if configure_logging:
            configure_tool_logging()

    def as_list(self) -> list[BaseTool]:
        """Return all five tools for LangGraph or an agent tool list."""
        return [
            self.web_research,
            self.knowledge_base,
            self.competitor_analysis_tool,
            self.sales_analysis_tool,
            self.sql,
            self.memory_tool,
            self.report,
        ]

    @property
    def web_research(self) -> BaseTool:
        provider = self.web_provider

        @tool("web_research", args_schema=WebResearchInput)
        @logged_tool("web_research")
        def web_research(
            query: str, urls: list[str] | None = None, max_results: int = 5
        ) -> list[WebResearchOutput]:
            request = WebResearchInput(query=query, urls=urls or [], max_results=max_results)
            sources = [
                WebResearchOutput.model_validate(provider.fetch(url)) for url in request.urls
            ]
            if not sources:
                sources = [
                    WebResearchOutput.model_validate(source)
                    for source in provider.search(request.query, request.max_results)
                ]
            unique_sources = list({source.url: source for source in sources}.values())[
                : request.max_results
            ]
            log_event(LOGGER, "web_research", sources_found=len(unique_sources))
            return unique_sources

        return web_research

    @property
    def knowledge_base(self) -> BaseTool:
        retriever = self.retriever

        @tool("knowledge_base", args_schema=KnowledgeBaseInput)
        @logged_tool("knowledge_base")
        def knowledge_base(query: str, limit: int = 5) -> KnowledgeBaseOutput:
            request = KnowledgeBaseInput(query=query, limit=limit)
            if retriever is None:
                raise RuntimeError("knowledge-base retriever is not configured")
            documents = deduplicate_documents(
                retriever.invoke(request.query),
                limit=request.limit,
            )
            return KnowledgeBaseOutput(
                query=request.query,
                documents=[_knowledge_document(document) for document in documents],
            )

        return knowledge_base

    @property
    def sql(self) -> BaseTool:
        service = self.sql_service

        @tool("sql", args_schema=SQLToolInput)
        @logged_tool("sql")
        def sql(question: str) -> SQLToolOutput:
            request = SQLToolInput(question=question)
            if is_sales_intent(request.question):
                analysis = self.sales_analysis_service.analyze(request.question)
                quarterly_result = analysis.sql_results[0]
                return SQLToolOutput(
                    result=TextToSQLResponse(
                        question=request.question,
                        sql_query=quarterly_result.query,
                        result=quarterly_result,
                    ),
                    sales_analysis=_sales_tool_output(analysis),
                )
            if service is None:
                raise RuntimeError("SQL service is not configured")
            return SQLToolOutput(result=service.run(request.question))

        return sql

    @property
    def competitor_analysis_tool(self) -> BaseTool:
        """Analyze competitor and pricing CSV datasets."""
        service = self.competitor_analysis_service

        @tool("competitor_analysis_tool", args_schema=CompetitorAnalysisInput)
        @logged_tool("competitor_analysis_tool")
        def competitor_analysis_tool(query: str = "") -> CompetitorAnalysisToolOutput:
            result = service.analyze(query)
            return CompetitorAnalysisToolOutput(
                analyses=result.analyses,
                records_processed=result.records_processed,
                competitors_loaded=result.competitors_loaded,
                pricing_loaded=result.pricing_loaded,
            )

        return competitor_analysis_tool

    @property
    def sales_analysis_tool(self) -> BaseTool:
        """Analyze quarterly sales using generated and validated SQL."""
        service = self.sales_analysis_service

        @tool("sales_analysis_tool", args_schema=SalesAnalysisInput)
        @logged_tool("sales_analysis_tool")
        def sales_analysis_tool(question: str) -> SalesAnalysisToolOutput:
            result = service.analyze(question)
            return _sales_tool_output(result)

        return sales_analysis_tool

    @property
    def memory_tool(self) -> BaseTool:
        memory = self.memory

        @tool("memory", args_schema=MemoryToolInput)
        @logged_tool("memory")
        def memory_tool(
            operation: Literal["recall", "save_message", "save_fact", "save_report"],
            session_id: str,
            user_id: str,
            query: str | None = None,
            content: str | None = None,
            role: Literal["user", "assistant", "system"] | None = None,
            title: str | None = None,
            report_id: UUID | None = None,
            message_limit: int = 50,
            result_limit: int = 10,
        ) -> MemoryToolOutput:
            request = MemoryToolInput(
                operation=operation,
                session_id=session_id,
                user_id=user_id,
                query=query,
                content=content,
                role=role,
                title=title,
                report_id=report_id,
                message_limit=message_limit,
                result_limit=result_limit,
            )
            if memory is None:
                raise RuntimeError("memory is not configured")
            if request.operation == "recall":
                recall = memory.recall(
                    session_id=request.session_id,
                    user_id=request.user_id,
                    query=request.query,
                    message_limit=request.message_limit,
                    semantic_limit=request.result_limit,
                )
                return MemoryToolOutput(operation=request.operation, recall=recall)
            if not request.content:
                raise ValueError(f"content is required for {request.operation}")
            if request.operation == "save_message":
                if request.role is None:
                    raise ValueError("role is required when saving a message")
                message = memory.episodic.append_message(
                    MemoryMessage(
                        session_id=request.session_id,
                        user_id=request.user_id,
                        role=request.role,
                        content=request.content,
                    )
                )
                return MemoryToolOutput(operation=request.operation, message=message)
            if request.operation == "save_fact":
                entry = memory.semantic.save(
                    MemoryEntry(
                        memory_type=MemoryType.SEMANTIC,
                        content=request.content,
                        user_id=request.user_id,
                    )
                )
                return MemoryToolOutput(operation=request.operation, entry=entry)
            if request.title is None:
                raise ValueError("title is required when saving a report")
            report = memory.episodic.save_report(
                ReportMemory(
                    report_id=request.report_id or uuid4(),
                    session_id=request.session_id,
                    user_id=request.user_id,
                    title=request.title,
                    content=request.content,
                )
            )
            return MemoryToolOutput(operation=request.operation, report=report)

        return memory_tool

    @property
    def report(self) -> BaseTool:
        memory = self.memory

        @tool("report", args_schema=ReportToolInput)
        @logged_tool("report")
        def report(
            title: str,
            executive_summary: str,
            sections: dict[str, str],
            recommendations: list[str] | None = None,
            sources: list[SourceReference] | None = None,
            request_id: int | None = None,
            session_id: str | None = None,
            user_id: str | None = None,
            persist: bool = False,
        ) -> ReportToolOutput:
            request = ReportToolInput(
                title=title,
                executive_summary=executive_summary,
                sections=sections,
                recommendations=recommendations or [],
                sources=sources or [],
                request_id=request_id,
                session_id=session_id,
                user_id=user_id,
                persist=persist,
            )
            draft = ReportOutput(
                request_id=request.request_id,
                title=request.title,
                executive_summary=request.executive_summary,
                sections=request.sections,
                recommendations=request.recommendations,
                sources=request.sources,
            )
            persisted = False
            if request.persist:
                if memory is None or not request.session_id or not request.user_id:
                    raise ValueError("memory, session_id, and user_id are required to persist")
                memory.episodic.save_report(
                    ReportMemory(
                        report_id=draft.report_id,
                        session_id=request.session_id,
                        user_id=request.user_id,
                        title=draft.title,
                        content=draft.executive_summary,
                    )
                )
                persisted = True
            return ReportToolOutput(report=draft, persisted=persisted)

        return report


def create_agent_tools(**dependencies: object) -> AgentTools:
    """Create the five configured tools with injected service dependencies."""
    return AgentTools(**dependencies)  # type: ignore[arg-type]


def _sales_tool_output(result: SalesAnalysisResult) -> SalesAnalysisToolOutput:
    return SalesAnalysisToolOutput(
        analyses=result.analyses,
        sql_results=result.sql_results,
        top_products=result.top_products,
        product_performance=result.product_performance,
        total_revenue=result.total_revenue,
        best_quarter=result.best_quarter,
        revenue_trend=result.revenue_trend,
        records_processed=result.records_processed,
        csv_loaded=result.csv_loaded,
        database_loaded=result.database_loaded,
    )


def _knowledge_document(document: Document) -> KnowledgeBaseDocument:
    metadata = {str(key): str(value) for key, value in document.metadata.items()}
    source = metadata.get("source", "knowledge-base")
    file_name = metadata.get("file_name") or Path(source).name or source
    title = metadata.get("title") or file_name
    return KnowledgeBaseDocument(
        content=document.page_content,
        source=SourceReference(
            source=source,
            title=title,
            locator=source,
            source_type=SourceType.KNOWLEDGE_BASE,
            file_name=file_name,
        ),
        retrieval_score=float(document.metadata.get("retrieval_score", 0.0)),
    )


__all__ = [
    "AgentTools",
    "TavilyWebResearchProvider",
    "WebResearchProvider",
    "create_agent_tools",
]
