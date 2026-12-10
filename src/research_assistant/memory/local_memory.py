"""In-process, file-persisted memory client usable without a Redis server.

Implements the exact subset of Redis commands that ``EpisodicMemory`` and
``SemanticMemory`` call through ``RedisMemoryStore.client``, so an instance of
this class is a drop-in replacement wherever a ``redis.Redis`` client is
expected. No network service or extra dependency is required.
"""

from __future__ import annotations

import json
import threading
from builtins import set as set_type
from pathlib import Path
from typing import Any


class LocalMemoryClient:
    """Thread-safe, optionally file-persisted stand-in for a Redis client."""

    def __init__(self, persist_path: Path | None = None) -> None:
        self._lock = threading.RLock()
        self._persist_path = persist_path
        self._values: dict[str, str] = {}
        self._lists: dict[str, list[str]] = {}
        self._hashes: dict[str, dict[str, Any]] = {}
        self._sorted_sets: dict[str, dict[str, float]] = {}
        self._sets: dict[str, set_type[str]] = {}
        if self._persist_path is not None and self._persist_path.exists():
            self._load()

    def ping(self) -> bool:
        return True

    def expire(self, key: str, seconds: int) -> bool:
        del key, seconds  # No TTL enforcement; lifetime is bounded by the process/file.
        return True

    def set(self, key: str, value: str) -> bool:
        with self._lock:
            self._values[key] = value
            self._save()
        return True

    def get(self, key: str) -> str | None:
        with self._lock:
            return self._values.get(key)

    def rpush(self, key: str, *values: str) -> int:
        with self._lock:
            entries = self._lists.setdefault(key, [])
            entries.extend(values)
            self._save()
            return len(entries)

    def lrange(self, key: str, start: int, end: int) -> list[str]:
        with self._lock:
            values = self._lists.get(key, [])
            if start < 0:
                start = max(len(values) + start, 0)
            if end < 0:
                end = len(values) + end
            return values[start : end + 1]

    def llen(self, key: str) -> int:
        with self._lock:
            return len(self._lists.get(key, []))

    def hset(self, key: str, mapping: dict[str, Any]) -> int:
        with self._lock:
            self._hashes.setdefault(key, {}).update(mapping)
            self._save()
            return len(mapping)

    def hgetall(self, key: str) -> dict[str, Any]:
        with self._lock:
            return self._hashes.get(key, {}).copy()

    def zadd(self, key: str, mapping: dict[str, float]) -> int:
        with self._lock:
            self._sorted_sets.setdefault(key, {}).update(mapping)
            self._save()
            return len(mapping)

    def zrevrange(self, key: str, start: int, end: int) -> list[str]:
        with self._lock:
            values = sorted(
                self._sorted_sets.get(key, {}).items(), key=lambda item: item[1], reverse=True
            )
            if end < 0:
                end = len(values) + end
            return [member for member, _ in values[start : end + 1]]

    def sadd(self, key: str, *values: str) -> int:
        with self._lock:
            members = self._sets.setdefault(key, set())
            before = len(members)
            members.update(values)
            self._save()
            return len(members) - before

    def smembers(self, key: str) -> set_type[str]:
        with self._lock:
            return self._sets.get(key, set()).copy()

    def _save(self) -> None:
        if self._persist_path is None:
            return
        payload = {
            "values": self._values,
            "lists": self._lists,
            "hashes": self._hashes,
            "sorted_sets": self._sorted_sets,
            "sets": {key: sorted(members) for key, members in self._sets.items()},
        }
        self._persist_path.parent.mkdir(parents=True, exist_ok=True)
        self._persist_path.write_text(json.dumps(payload), encoding="utf-8")

    def _load(self) -> None:
        assert self._persist_path is not None
        payload = json.loads(self._persist_path.read_text(encoding="utf-8"))
        self._values = payload.get("values", {})
        self._lists = payload.get("lists", {})
        self._hashes = payload.get("hashes", {})
        self._sorted_sets = payload.get("sorted_sets", {})
        self._sets = {key: set(members) for key, members in payload.get("sets", {}).items()}


__all__ = ["LocalMemoryClient"]
