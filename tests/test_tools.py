from __future__ import annotations

import json

from langchain_core.documents import Document
from sqlalchemy import create_engine, text

from research_assistant.memory import AgentMemory, EpisodicMemory, RedisMemoryStore, SemanticMemory
from research_assistant.models import SQLQuery
from research_assistant.text_to_sql import TextToSQLService
from research_assistant.tools import AgentTools, TavilyWebResearchProvider


class FakeWebProvider:
    def search(self, query: str, max_results: int):
        return [
            {
                "source": "example.com",
                "url": "https://example.com",
                "title": query,
                "summary": "A result.",
            }
        ][:max_results]

    def fetch(self, url: str):
        return {
            "source": "example.com",
            "url": url,
            "title": "Example",
            "summary": "Fetched content.",
        }


class FakeRetriever:
    def invoke(self, query: str) -> list[Document]:
        document = Document(
            page_content=f"Answer for {query}",
            metadata={"source": "policy.pdf", "retrieval_score": 0.91},
        )
        return [document, document]


class FakeGenerator:
    def generate(self, question: str, schema: str) -> SQLQuery:
        return SQLQuery(query="SELECT name FROM products", purpose=question)


class FakeRedis:
    def __init__(self) -> None:
        self.values: dict[str, str] = {}
        self.lists: dict[str, list[str]] = {}
        self.hashes: dict[str, dict[str, object]] = {}
        self.sorted_sets: dict[str, dict[str, float]] = {}
        self.sets: dict[str, set[str]] = {}

    def ping(self) -> bool:
        return True

    def expire(self, key: str, seconds: int) -> bool:
        return True

    def set(self, key: str, value: str) -> bool:
        self.values[key] = value
        return True

    def get(self, key: str) -> str | None:
        return self.values.get(key)

    def rpush(self, key: str, *values: str) -> int:
        self.lists.setdefault(key, []).extend(values)
        return len(self.lists[key])

    def lrange(self, key: str, start: int, end: int) -> list[str]:
        values = self.lists.get(key, [])
        return values[start : end + 1 if end >= 0 else None]

    def llen(self, key: str) -> int:
        return len(self.lists.get(key, []))

    def hset(self, key: str, mapping: dict[str, object]) -> int:
        self.hashes.setdefault(key, {}).update(mapping)
        return len(mapping)

    def hgetall(self, key: str) -> dict[str, object]:
        return self.hashes.get(key, {}).copy()

    def zadd(self, key: str, mapping: dict[str, float]) -> int:
        self.sorted_sets.setdefault(key, {}).update(mapping)
        return len(mapping)

    def zrevrange(self, key: str, start: int, end: int) -> list[str]:
        values = sorted(
            self.sorted_sets.get(key, {}).items(), key=lambda item: item[1], reverse=True
        )
        return [member for member, _ in values[start : end + 1]]

    def sadd(self, key: str, *values: str) -> int:
        self.sets.setdefault(key, set()).update(values)
        return len(values)

    def smembers(self, key: str) -> set[str]:
        return self.sets.get(key, set()).copy()


def test_all_tools_have_pydantic_schemas_and_return_structured_values() -> None:
    engine = create_engine("sqlite:///:memory:")
    with engine.begin() as connection:
        connection.execute(text("CREATE TABLE products (name TEXT)"))
        connection.execute(text("INSERT INTO products VALUES ('Alpha')"))
    memory_store = RedisMemoryStore(FakeRedis())  # type: ignore[arg-type]
    tools = AgentTools(
        web_provider=FakeWebProvider(),
        retriever=FakeRetriever(),  # type: ignore[arg-type]
        sql_service=TextToSQLService(engine, FakeGenerator()),
        memory=AgentMemory(EpisodicMemory(memory_store), SemanticMemory(memory_store)),
        configure_logging=False,
    )

    web = tools.web_research.invoke({"query": "alpha"})
    kb = tools.knowledge_base.invoke({"query": "policy"})
    sql = tools.sql.invoke({"question": "list products"})
    memory = tools.memory_tool.invoke(
        {
            "operation": "save_message",
            "session_id": "s1",
            "user_id": "u1",
            "role": "user",
            "content": "hello",
        }
    )
    report = tools.report.invoke(
        {"title": "Report", "executive_summary": "Summary", "sections": {"Findings": "Details"}}
    )

    assert web[0].title == "alpha"
    assert web[0].source == "example.com"
    assert web[0].summary == "A result."
    assert web[0].url == "https://example.com"
    assert len(kb.documents) == 1
    assert kb.documents[0].source.source == "policy.pdf"
    assert kb.documents[0].retrieval_score == 0.91
    assert sql.result.result.rows[0]["name"] == "Alpha"
    assert memory.message is not None
    assert report.report.title == "Report"


def test_web_research_can_fetch_explicit_urls() -> None:
    tools = AgentTools(web_provider=FakeWebProvider(), configure_logging=False)
    result = tools.web_research.invoke({"query": "ignored", "urls": ["https://example.com"]})
    assert result[0].url == "https://example.com"


def test_tavily_search_maps_external_results(monkeypatch) -> None:
    captured: dict[str, object] = {}

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def read(self) -> bytes:
            return json.dumps(
                {
                    "results": [
                        {
                            "title": "Enterprise AI Market Outlook",
                            "url": "https://research.example/ai-market",
                            "content": "Enterprise adoption and investment continue to grow.",
                        }
                    ]
                }
            ).encode("utf-8")

    def fake_urlopen(request, timeout: int):
        captured["request"] = request
        captured["timeout"] = timeout
        return FakeResponse()

    monkeypatch.setattr("research_assistant.tools.tools.urlopen", fake_urlopen)
    provider = TavilyWebResearchProvider("test-tavily-key", timeout_seconds=3)

    results = provider.search("AI market trends", 5)

    assert len(results) == 1
    assert results[0].source == "research.example"
    assert results[0].title == "Enterprise AI Market Outlook"
    assert results[0].summary == "Enterprise adoption and investment continue to grow."
    assert results[0].url == "https://research.example/ai-market"
    request_payload = json.loads(captured["request"].data.decode("utf-8"))
    assert request_payload["query"] == "AI market trends"
    assert request_payload["api_key"] == "test-tavily-key"
    assert captured["timeout"] == 3


def test_tavily_search_truncates_oversized_content(monkeypatch) -> None:
    """Tavily's content field can exceed WebResearchOutput's limits and must be truncated."""

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def read(self) -> bytes:
            return json.dumps(
                {
                    "results": [
                        {
                            "title": "T" * 2_000,
                            "url": "https://research.example/long-article",
                            "content": "C" * 15_000,
                        }
                    ]
                }
            ).encode("utf-8")

    monkeypatch.setattr(
        "research_assistant.tools.tools.urlopen", lambda request, timeout: FakeResponse()
    )
    provider = TavilyWebResearchProvider("test-tavily-key", timeout_seconds=3)

    results = provider.search("AI market trends", 5)

    assert len(results) == 1
    assert len(results[0].title) == 1_000
    assert len(results[0].summary) == 10_000


def test_web_research_logs_number_of_sources(monkeypatch) -> None:
    events: list[tuple[str, dict[str, int]]] = []

    def capture_event(logger, event: str, **fields: int) -> None:
        events.append((event, fields))

    monkeypatch.setattr("research_assistant.tools.tools.log_event", capture_event)
    tools = AgentTools(web_provider=FakeWebProvider(), configure_logging=False)

    results = tools.web_research.invoke({"query": "industry trends"})

    assert len(results) == 1
    assert events == [("web_research", {"sources_found": 1})]
