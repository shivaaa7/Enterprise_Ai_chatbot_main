"""Milestone 4 dataset ingestion orchestration.

Validates the JSON configuration/dataset artifacts (``evaluation_dataset.json``,
``guardrail_dataset.json``, ``mcp_config.json``, ``agent_registry.json``) and
profiles the pre-built ``sales.db`` SQLite database. This composes the
reusable loaders in ``json_loaders`` and ``sqlite_inspector``; it does not
duplicate or modify the existing CSV-to-SQLite ``DataIngestionService``.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .json_loaders import (
    load_agent_registry,
    load_evaluation_dataset,
    load_guardrail_dataset,
    load_mcp_config,
)
from .profiling import count_by, profile_json_records
from .sqlite_inspector import SQLiteDatabaseProfile, load_sqlite_database


@dataclass(frozen=True)
class Milestone4DatasetReport:
    """Consolidated validation + profiling summary for the Milestone 4 artifacts."""

    generated_at: str
    evaluation_dataset: dict[str, Any]
    guardrail_dataset: dict[str, Any]
    mcp_config: dict[str, Any]
    agent_registry: dict[str, Any]
    sales_database: SQLiteDatabaseProfile | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "generated_at": self.generated_at,
            "evaluation_dataset": self.evaluation_dataset,
            "guardrail_dataset": self.guardrail_dataset,
            "mcp_config": self.mcp_config,
            "agent_registry": self.agent_registry,
            "sales_database": asdict(self.sales_database) if self.sales_database else None,
        }

    def write_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2, default=str), encoding="utf-8")


class Milestone4DatasetIngestionService:
    """Validate and profile the Milestone 4 JSON/config/database artifacts."""

    def __init__(self, data_directory: Path) -> None:
        self.data_directory = data_directory

    def ingest_all(self) -> Milestone4DatasetReport:
        evaluation_path = self.data_directory / "evaluation_dataset.json"
        guardrail_path = self.data_directory / "guardrail_dataset.json"
        mcp_path = self.data_directory / "mcp_config.json"
        registry_path = self.data_directory / "agent_registry.json"
        sales_db_path = self.data_directory / "sales.db"

        evaluation_cases = load_evaluation_dataset(evaluation_path)
        guardrail_cases = load_guardrail_dataset(guardrail_path)
        mcp_config = load_mcp_config(mcp_path)
        agent_registry = load_agent_registry(registry_path)

        evaluation_profile = profile_json_records(
            "evaluation_dataset", str(evaluation_path), evaluation_cases
        )
        guardrail_profile = profile_json_records(
            "guardrail_dataset", str(guardrail_path), guardrail_cases
        )

        sales_profile = load_sqlite_database(sales_db_path) if sales_db_path.exists() else None

        hallucination_rate = (
            round(sum(case.hallucination for case in evaluation_cases) / len(evaluation_cases), 4)
            if evaluation_cases
            else 0.0
        )

        return Milestone4DatasetReport(
            generated_at=datetime.now(UTC).isoformat(),
            evaluation_dataset={
                "record_count": len(evaluation_cases),
                "hallucination_rate": hallucination_rate,
                "field_stats": evaluation_profile.field_stats,
            },
            guardrail_dataset={
                "record_count": len(guardrail_cases),
                "by_category": count_by(guardrail_cases, lambda case: case.category),
                "by_expected_action": count_by(
                    guardrail_cases, lambda case: case.expected_action.value
                ),
                "field_stats": guardrail_profile.field_stats,
            },
            mcp_config={
                "server_name": mcp_config.server_name,
                "version": mcp_config.version,
                "tool_count": len(mcp_config.tools),
                "tools": mcp_config.tools,
            },
            agent_registry={
                "agent_count": len(agent_registry.agents),
                "agents": [
                    {"name": agent.name, "capabilities": agent.capabilities}
                    for agent in agent_registry.agents
                ],
            },
            sales_database=sales_profile,
        )
