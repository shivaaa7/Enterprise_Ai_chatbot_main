"""Request-scoped context sharing for MCP tool calls."""

from __future__ import annotations

from threading import RLock
from uuid import uuid4

from .schemas import MCPContext


class MCPContextStore:
    """Bounded in-process context store for a server lifecycle.

    Context is explicitly keyed by session and can be shared between sequential
    tool calls. Values are strings to prevent accidental storage of arbitrary
    SDK objects or secrets. Production deployments can replace this store with
    a distributed implementation without changing tool contracts.
    """

    def __init__(self, *, max_sessions: int = 1_000) -> None:
        if max_sessions < 1:
            raise ValueError("max_sessions must be positive")
        self.max_sessions = max_sessions
        self._contexts: dict[str, MCPContext] = {}
        self._lock = RLock()

    def create(
        self,
        *,
        session_id: str | None = None,
        user_id: str | None = None,
        values: dict[str, str] | None = None,
    ) -> MCPContext:
        context = MCPContext(
            request_id=str(uuid4()),
            session_id=session_id,
            user_id=user_id,
            values=values or {},
        )
        if session_id is not None:
            self.put(context)
        return context

    def put(self, context: MCPContext) -> None:
        if context.session_id is None:
            return
        with self._lock:
            if (
                context.session_id not in self._contexts
                and len(self._contexts) >= self.max_sessions
            ):
                oldest = next(iter(self._contexts))
                del self._contexts[oldest]
            self._contexts[context.session_id] = context

    def get(self, session_id: str) -> MCPContext | None:
        with self._lock:
            return self._contexts.get(session_id)

    def share(self, session_id: str, values: dict[str, str]) -> MCPContext:
        """Merge values into an existing session context."""
        current = self.get(session_id) or self.create(session_id=session_id)
        updated = current.model_copy(update={"values": {**current.values, **values}})
        self.put(updated)
        return updated


__all__ = ["MCPContextStore"]
