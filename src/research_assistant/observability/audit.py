"""Durable append-only JSONL storage for governance events."""

from __future__ import annotations

import os
from pathlib import Path
from threading import RLock

from .schemas import ObservabilityEvent


class JSONLAuditStore:
    """Persist validated events as one JSON object per line with an fsync boundary."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._lock = RLock()

    def append(self, event: ObservabilityEvent) -> None:
        """Append and flush one complete event record."""
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as audit_file:
                audit_file.write(event.model_dump_json() + "\n")
                audit_file.flush()
                os.fsync(audit_file.fileno())

    def load(self, *, limit: int) -> tuple[ObservabilityEvent, ...]:
        """Load the newest valid events for dashboard continuity after restart."""
        if not self.path.is_file():
            return ()
        with self._lock:
            lines = self.path.read_text(encoding="utf-8").splitlines()
        return tuple(
            ObservabilityEvent.model_validate_json(line)
            for line in lines[-limit:]
            if line.strip()
        )


__all__ = ["JSONLAuditStore"]
