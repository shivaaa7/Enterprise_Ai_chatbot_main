from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import pytest

from research_assistant.config.settings import get_settings
from research_assistant.memory import (
    AgentMemory,
    EpisodicMemory,
    LocalMemoryClient,
    MemoryStoreError,
    RedisMemoryStore,
    SemanticMemory,
    create_agent_memory,
)
from research_assistant.models import MemoryEntry, MemoryMessage, MemoryType, ReportMemory


class FakeRedis:
    def __init__(self) -> None:
        self.values: dict[str, str] = {}
        self.lists: dict[str, list[str]] = {}
        self.hashes: dict[str, dict[str, Any]] = {}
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
        if start < 0:
            start = max(len(values) + start, 0)
        if end < 0:
            end = len(values) + end
        return values[start : end + 1]

    def llen(self, key: str) -> int:
        return len(self.lists.get(key, []))

    def hset(self, key: str, mapping: dict[str, Any]) -> int:
        self.hashes.setdefault(key, {}).update(mapping)
        return len(mapping)

    def hgetall(self, key: str) -> dict[str, Any]:
        return self.hashes.get(key, {}).copy()

    def zadd(self, key: str, mapping: dict[str, float]) -> int:
        self.sorted_sets.setdefault(key, {}).update(mapping)
        return len(mapping)

    def zrevrange(self, key: str, start: int, end: int) -> list[str]:
        values = sorted(
            self.sorted_sets.get(key, {}).items(), key=lambda item: item[1], reverse=True
        )
        if end < 0:
            end = len(values) + end
        return [member for member, _ in values[start : end + 1]]

    def sadd(self, key: str, *values: str) -> int:
        before = len(self.sets.setdefault(key, set()))
        self.sets[key].update(values)
        return len(self.sets[key]) - before

    def smembers(self, key: str) -> set[str]:
        return self.sets.get(key, set()).copy()


@pytest.fixture
def memory() -> AgentMemory:
    store = RedisMemoryStore(FakeRedis(), ttl_seconds=3600)  # type: ignore[arg-type]
    return AgentMemory(EpisodicMemory(store), SemanticMemory(store))


def test_episodic_memory_stores_conversation_and_report(memory: AgentMemory):
    now = datetime.now(UTC)
    memory.episodic.append_message(
        MemoryMessage(
            session_id="session-1",
            user_id="user-1",
            role="user",
            content="Compare enterprise products",
            created_at=now,
        )
    )
    memory.episodic.append_message(
        MemoryMessage(
            session_id="session-1",
            user_id="user-1",
            role="assistant",
            content="The enterprise plan is highest value.",
            created_at=now,
        )
    )
    report = memory.episodic.save_report(
        ReportMemory(
            session_id="session-1",
            user_id="user-1",
            title="Product comparison",
            content="Enterprise plan comparison",
            created_at=now,
        )
    )

    recall = memory.recall(session_id="session-1", user_id="user-1")

    assert [message.content for message in recall.messages] == [
        "Compare enterprise products",
        "The enterprise plan is highest value.",
    ]
    assert recall.reports[0].report_id == report.report_id


def test_semantic_memory_recalls_relevant_user_facts(memory: AgentMemory):
    memory.semantic.save(
        MemoryEntry(
            memory_type=MemoryType.PREFERENCE,
            content="The user prefers concise enterprise pricing reports.",
            user_id="user-1",
            importance=0.9,
        )
    )
    memory.semantic.save(
        MemoryEntry(
            memory_type=MemoryType.SEMANTIC,
            content="The user prefers consumer product summaries.",
            user_id="user-2",
        )
    )

    entries = memory.semantic.search("enterprise pricing", user_id="user-1")

    assert len(entries) == 1
    assert entries[0].user_id == "user-1"


def test_memory_isolation_rejects_other_users():
    store = RedisMemoryStore(FakeRedis())  # type: ignore[arg-type]
    episodic = EpisodicMemory(store)
    episodic.append_message(
        MemoryMessage(session_id="private", user_id="owner", role="user", content="secret")
    )

    with pytest.raises(MemoryStoreError, match="does not belong"):
        episodic.get_conversation("private", user_id="other-user")


def test_memory_ping():
    store = RedisMemoryStore(FakeRedis())  # type: ignore[arg-type]

    assert store.ping() is True


def test_local_memory_client_works_without_a_redis_server(tmp_path):
    """MEMORY_BACKEND=local must provide full memory functionality with no Redis."""
    persist_path = tmp_path / "agent_memory_local.json"
    store = RedisMemoryStore(
        LocalMemoryClient(persist_path=persist_path),  # type: ignore[arg-type]
        ttl_seconds=3600,
    )
    memory = AgentMemory(EpisodicMemory(store), SemanticMemory(store))
    now = datetime.now(UTC)

    memory.episodic.append_message(
        MemoryMessage(
            session_id="session-1",
            user_id="user-1",
            role="user",
            content="Compare enterprise products",
            created_at=now,
        )
    )
    memory.semantic.save(
        MemoryEntry(
            memory_type=MemoryType.PREFERENCE,
            content="The user prefers concise enterprise pricing reports.",
            user_id="user-1",
            importance=0.9,
        )
    )

    recall = memory.recall(session_id="session-1", user_id="user-1", query="enterprise pricing")
    assert recall.messages[0].content == "Compare enterprise products"
    assert recall.semantic_entries[0].user_id == "user-1"

    # Data must survive a fresh client (simulating an app restart) via the persisted file.
    restarted_store = RedisMemoryStore(
        LocalMemoryClient(persist_path=persist_path),  # type: ignore[arg-type]
    )
    restarted_memory = AgentMemory(EpisodicMemory(restarted_store), SemanticMemory(restarted_store))
    reloaded = restarted_memory.recall(session_id="session-1", user_id="user-1")
    assert reloaded.messages[0].content == "Compare enterprise products"


def test_create_agent_memory_local_backend_requires_no_redis(tmp_path, monkeypatch):
    """create_agent_memory() must work end-to-end with MEMORY_BACKEND=local."""
    monkeypatch.setenv("MEMORY_BACKEND", "local")
    monkeypatch.setenv("MEMORY_LOCAL_PERSIST_PATH", str(tmp_path / "memory.json"))
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    get_settings.cache_clear()
    try:
        memory = create_agent_memory()
        memory.episodic.append_message(
            MemoryMessage(
                session_id="session-1", user_id="user-1", role="user", content="hello"
            )
        )
        recall = memory.recall(session_id="session-1", user_id="user-1")
        assert recall.messages[0].content == "hello"
    finally:
        get_settings.cache_clear()
