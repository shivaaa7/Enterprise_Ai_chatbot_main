"""Redis-backed episodic and semantic memory for LangGraph workflows."""

from __future__ import annotations

import re
from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any

from redis import Redis
from redis.exceptions import RedisError

from research_assistant.logger import get_logger, log_event
from research_assistant.models import (
    MemoryEntry,
    MemoryMessage,
    MemoryRecall,
    ReportMemory,
    SessionSummary,
)

LOGGER = get_logger("memory")


class MemoryStoreError(RuntimeError):
    """Raised when Redis memory persistence or retrieval fails."""


class RedisMemoryStore:
    """Low-level Redis adapter with namespaced keys and optional TTLs."""

    def __init__(
        self,
        client: Redis,
        *,
        namespace: str = "research-assistant:memory",
        ttl_seconds: int | None = None,
    ) -> None:
        if not namespace.strip():
            raise ValueError("namespace cannot be empty")
        if ttl_seconds is not None and ttl_seconds < 1:
            raise ValueError("ttl_seconds must be greater than zero")
        self.client = client
        self.namespace = namespace.rstrip(":")
        self.ttl_seconds = ttl_seconds

    @classmethod
    def from_url(
        cls,
        url: str,
        *,
        namespace: str = "research-assistant:memory",
        ttl_seconds: int | None = None,
    ) -> RedisMemoryStore:
        """Create a Redis adapter from a Redis URL."""
        return cls(
            Redis.from_url(url, decode_responses=True),
            namespace=namespace,
            ttl_seconds=ttl_seconds,
        )

    def ping(self) -> bool:
        """Check Redis availability."""
        try:
            return bool(self.client.ping())
        except RedisError as error:
            raise MemoryStoreError("Redis health check failed") from error

    def _key(self, *parts: str) -> str:
        return ":".join((self.namespace, *parts))

    def _touch(self, *keys: str) -> None:
        if self.ttl_seconds is not None:
            for key in keys:
                self.client.expire(key, self.ttl_seconds)

    @staticmethod
    def _decode(value: Any) -> str:
        if isinstance(value, bytes):
            return value.decode("utf-8")
        return str(value)

    @staticmethod
    def _now() -> datetime:
        return datetime.now(UTC)

    def _run(self, operation: Any) -> Any:
        try:
            return operation()
        except RedisError as error:
            raise MemoryStoreError("Redis memory operation failed") from error


class EpisodicMemory:
    """Conversation and report history stored for each LangGraph session."""

    def __init__(self, store: RedisMemoryStore) -> None:
        self.store = store

    def append_message(self, message: MemoryMessage) -> MemoryMessage:
        """Append a user, assistant, or system message to a session."""
        message_key = self.store._key("session", message.session_id, "messages")
        meta_key = self.store._key("session", message.session_id, "meta")
        sessions_key = self.store._key("sessions")
        payload = message.model_dump_json()
        timestamp = message.created_at.timestamp()

        def operation() -> None:
            self.store.client.rpush(message_key, payload)
            self.store.client.hset(
                meta_key,
                mapping={
                    "user_id": message.user_id,
                    "message_count": self.store.client.llen(message_key),
                    "last_activity_at": message.created_at.isoformat(),
                },
            )
            self.store.client.zadd(sessions_key, {message.session_id: timestamp})
            self.store._touch(message_key, meta_key)

        self.store._run(operation)
        return message

    def get_conversation(
        self,
        session_id: str,
        *,
        user_id: str,
        limit: int | None = None,
    ) -> list[MemoryMessage]:
        """Retrieve a session's messages, newest messages returned last."""
        self._assert_session_owner(session_id, user_id)
        key = self.store._key("session", session_id, "messages")
        start = -limit if limit is not None else 0
        values = self.store._run(lambda: self.store.client.lrange(key, start, -1))
        return [MemoryMessage.model_validate_json(self.store._decode(value)) for value in values]

    def save_report(self, report: ReportMemory) -> ReportMemory:
        """Persist a report and attach it to its originating session."""
        report_key = self.store._key("report", str(report.report_id))
        report_index = self.store._key("session", report.session_id, "reports")
        meta_key = self.store._key("session", report.session_id, "meta")
        sessions_key = self.store._key("sessions")

        def operation() -> None:
            self.store.client.set(report_key, report.model_dump_json())
            self.store.client.rpush(report_index, str(report.report_id))
            self.store.client.hset(
                meta_key,
                mapping={
                    "user_id": report.user_id,
                    "last_activity_at": report.created_at.isoformat(),
                },
            )
            self.store.client.zadd(sessions_key, {report.session_id: report.created_at.timestamp()})
            self.store._touch(report_key, report_index, meta_key)

        self.store._run(operation)
        return report

    def get_reports(
        self,
        session_id: str,
        *,
        user_id: str,
        limit: int | None = None,
    ) -> list[ReportMemory]:
        """Retrieve reports saved during a session."""
        self._assert_session_owner(session_id, user_id)
        index_key = self.store._key("session", session_id, "reports")
        start = -limit if limit is not None else 0
        identifiers = self.store._run(lambda: self.store.client.lrange(index_key, start, -1))
        reports: list[ReportMemory] = []
        for identifier in identifiers:
            report_key = self.store._key("report", self.store._decode(identifier))
            payload = self.store._run(lambda key=report_key: self.store.client.get(key))
            if payload is not None:
                reports.append(ReportMemory.model_validate_json(self.store._decode(payload)))
        return reports

    def recall_sessions(self, user_id: str, *, limit: int = 10) -> list[SessionSummary]:
        """Recall the user's most recently active sessions."""
        if limit < 1:
            raise ValueError("limit must be greater than zero")
        session_ids = self.store._run(
            lambda: self.store.client.zrevrange(self.store._key("sessions"), 0, limit * 5 - 1)
        )
        summaries: list[SessionSummary] = []
        for raw_session_id in session_ids:
            session_id = self.store._decode(raw_session_id)
            meta_key = self.store._key("session", session_id, "meta")
            metadata = self.store._run(lambda key=meta_key: self.store.client.hgetall(key))
            if self.store._decode(metadata.get("user_id", "")) != user_id:
                continue
            summaries.append(
                SessionSummary(
                    session_id=session_id,
                    user_id=user_id,
                    message_count=int(self.store._decode(metadata.get("message_count", 0))),
                    last_activity_at=datetime.fromisoformat(
                        self.store._decode(metadata["last_activity_at"])
                    ),
                )
            )
            if len(summaries) == limit:
                break
        return summaries

    def _assert_session_owner(self, session_id: str, user_id: str) -> None:
        meta_key = self.store._key("session", session_id, "meta")
        metadata = self.store._run(lambda: self.store.client.hgetall(meta_key))
        owner = metadata.get("user_id")
        if owner is None:
            return
        if self.store._decode(owner) != user_id:
            raise MemoryStoreError("session does not belong to the requested user")


class SemanticMemory:
    """Durable facts and preferences with a Redis inverted-term index."""

    def __init__(self, store: RedisMemoryStore) -> None:
        self.store = store

    def save(self, entry: MemoryEntry) -> MemoryEntry:
        """Persist a semantic fact and index its searchable terms."""
        entry_key = self.store._key("semantic", str(entry.memory_id))
        all_entries_key = self.store._key("semantic", "all")
        terms = _terms(entry.content, entry.metadata)

        def operation() -> None:
            self.store.client.set(entry_key, entry.model_dump_json())
            self.store.client.sadd(all_entries_key, str(entry.memory_id))
            for term in terms:
                term_key = self.store._key("semantic", "term", term)
                self.store.client.sadd(term_key, str(entry.memory_id))
            if entry.user_id is not None:
                self.store.client.sadd(
                    self.store._key("semantic", "user", entry.user_id), str(entry.memory_id)
                )

        self.store._run(operation)
        return entry

    def search(
        self,
        query: str,
        *,
        user_id: str | None = None,
        limit: int = 10,
    ) -> list[MemoryEntry]:
        """Recall semantic entries using indexed term overlap and importance."""
        if not query.strip():
            raise ValueError("query cannot be empty")
        if limit < 1:
            raise ValueError("limit must be greater than zero")
        query_terms = _terms(query)
        candidate_ids: set[str] = set()
        for term in query_terms:
            term_key = self.store._key("semantic", "term", term)
            values = self._members(term_key)
            candidate_ids.update(self.store._decode(value) for value in values)
        if not candidate_ids:
            return []

        entries: list[tuple[int, float, MemoryEntry]] = []
        for identifier in candidate_ids:
            entry_key = self.store._key("semantic", identifier)
            payload = self.store._run(lambda key=entry_key: self.store.client.get(key))
            if payload is None:
                continue
            entry = MemoryEntry.model_validate_json(self.store._decode(payload))
            if entry.user_id not in (None, user_id):
                continue
            score = len(query_terms.intersection(_terms(entry.content, entry.metadata)))
            entries.append((score, entry.importance, entry))
        entries.sort(key=lambda item: (item[0], item[1], item[2].created_at), reverse=True)
        return [entry for _, _, entry in entries[:limit]]

    def _members(self, key: str) -> Any:
        return self.store._run(lambda: self.store.client.smembers(key))


def _terms(content: str, metadata: Mapping[str, object] | None = None) -> set[str]:
    values = [content]
    if metadata:
        values.extend(str(value) for value in metadata.values())
    return {term.lower() for value in values for term in re.findall(r"[a-zA-Z0-9_]+", value)}


class AgentMemory:
    """Facade exposing one memory object for LangGraph node dependencies."""

    def __init__(self, episodic: EpisodicMemory, semantic: SemanticMemory) -> None:
        self.episodic = episodic
        self.semantic = semantic

    def recall(
        self,
        *,
        session_id: str,
        user_id: str,
        query: str | None = None,
        message_limit: int = 50,
        semantic_limit: int = 10,
    ) -> MemoryRecall:
        """Build memory context that can be placed directly in graph state."""
        log_event(LOGGER, "memory.retrieval.started", message_limit=message_limit)
        messages = self.episodic.get_conversation(
            session_id, user_id=user_id, limit=message_limit
        )
        reports = self.episodic.get_reports(session_id, user_id=user_id, limit=semantic_limit)
        semantic_entries = (
            self.semantic.search(query, user_id=user_id, limit=semantic_limit) if query else []
        )
        recall = MemoryRecall(
            messages=messages,
            reports=reports,
            semantic_entries=semantic_entries,
        )
        log_event(
            LOGGER,
            "memory.retrieval.completed",
            message_count=len(recall.messages),
            report_count=len(recall.reports),
            semantic_count=len(recall.semantic_entries),
        )
        return recall


def create_agent_memory(
    redis_url: str | None = None,
    *,
    namespace: str = "research-assistant:memory",
    ttl_seconds: int | None = None,
) -> AgentMemory:
    """Create the configured AgentMemory facade.

    Uses Redis when ``MEMORY_BACKEND=redis`` (the default), or an in-process,
    file-persisted store when ``MEMORY_BACKEND=local``, which needs no Redis
    server.
    """
    from research_assistant.config.settings import get_settings
    from research_assistant.memory.local_memory import LocalMemoryClient

    settings = get_settings()
    resolved_ttl = ttl_seconds if ttl_seconds is not None else settings.redis_ttl_seconds
    if settings.memory_backend == "local":
        local_client = LocalMemoryClient(persist_path=settings.memory_local_persist_path)
        store = RedisMemoryStore(
            local_client,  # type: ignore[arg-type]  # duck-typed Redis command subset
            namespace=namespace,
            ttl_seconds=resolved_ttl,
        )
    else:
        store = RedisMemoryStore.from_url(
            redis_url or settings.redis_url,
            namespace=namespace,
            ttl_seconds=resolved_ttl,
        )
    return AgentMemory(EpisodicMemory(store), SemanticMemory(store))


__all__ = [
    "AgentMemory",
    "EpisodicMemory",
    "MemoryStoreError",
    "RedisMemoryStore",
    "SemanticMemory",
    "create_agent_memory",
]
