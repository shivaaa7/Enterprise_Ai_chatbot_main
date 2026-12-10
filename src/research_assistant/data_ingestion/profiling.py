"""Data profiling helpers shared across CSV, JSON, and database ingestion."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel


@dataclass(frozen=True)
class JSONArrayProfile:
    """Per-field null/distinct/numeric statistics for a validated record list."""

    name: str
    source: str
    record_count: int
    field_stats: dict[str, dict[str, Any]]


def profile_json_records[RecordT: BaseModel](
    name: str, source: str, records: Sequence[RecordT]
) -> JSONArrayProfile:
    """Compute per-field statistics for a sequence of validated Pydantic records."""
    if not records:
        return JSONArrayProfile(name=name, source=source, record_count=0, field_stats={})

    field_names = list(type(records[0]).model_fields.keys())
    field_stats: dict[str, dict[str, Any]] = {}
    for field in field_names:
        values = [getattr(record, field) for record in records]
        non_null = [value for value in values if value is not None]
        stats: dict[str, Any] = {
            "null_count": len(values) - len(non_null),
            "distinct_count": len({_hashable(value) for value in non_null}),
        }
        numeric_values = [
            value
            for value in non_null
            if isinstance(value, (int, float)) and not isinstance(value, bool)
        ]
        if numeric_values:
            stats["min"] = min(numeric_values)
            stats["max"] = max(numeric_values)
            stats["mean"] = round(sum(numeric_values) / len(numeric_values), 4)
        field_stats[field] = stats
    return JSONArrayProfile(
        name=name,
        source=source,
        record_count=len(records),
        field_stats=field_stats,
    )


def count_by[ItemT](items: Iterable[ItemT], key: Callable[[ItemT], str]) -> dict[str, int]:
    """Count items grouped by a string key, e.g. category or expected_action."""
    counts: dict[str, int] = {}
    for item in items:
        bucket = key(item)
        counts[bucket] = counts.get(bucket, 0) + 1
    return counts


def _hashable(value: Any) -> Any:
    if isinstance(value, list):
        return tuple(value)
    return value
