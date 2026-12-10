"""Orchestration service for validating and ingesting all project datasets."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .loaders import CSVLoader, LoadedDataset, SQLiteLoader, iter_csv_files
from .schemas import SCHEMAS


@dataclass(frozen=True)
class DatasetSummary:
    """Serializable summary for one ingested dataset."""

    name: str
    description: str
    source: str
    row_count: int
    columns: list[str]
    null_counts: dict[str, int]
    distinct_counts: dict[str, int]


@dataclass(frozen=True)
class RelationshipCheck:
    """Result of a known cross-dataset relationship check."""

    name: str
    from_dataset: str
    from_column: str
    to_dataset: str
    to_column: str
    matched: int
    unmatched: int
    status: str


@dataclass(frozen=True)
class IngestionReport:
    """Complete output of an ingestion run."""

    datasets: list[DatasetSummary]
    relationships: list[RelationshipCheck]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def write_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")


class DataIngestionService:
    """Validate CSV datasets, load them into SQLite, and produce summaries."""

    def __init__(
        self,
        data_directory: Path,
        database_url: str,
        csv_loader: CSVLoader | None = None,
    ) -> None:
        self.data_directory = data_directory
        self.csv_loader = csv_loader or CSVLoader()
        self.sqlite_loader = SQLiteLoader(database_url)

    def ingest_all(self) -> IngestionReport:
        """Ingest every recognized CSV and return dataset and relationship summaries."""
        loaded: dict[str, LoadedDataset] = {}
        for path in iter_csv_files(self.data_directory):
            schema = SCHEMAS.get(path.stem)
            if schema is None:
                raise ValueError(
                    f"Unrecognized dataset '{path.name}'. Add its schema before ingestion."
                )
            dataset = self.csv_loader.load(path, schema)
            self.sqlite_loader.replace_table(dataset)
            loaded[dataset.name] = dataset

        missing = sorted(set(SCHEMAS) - set(loaded))
        if missing:
            raise FileNotFoundError(f"Required datasets are missing: {', '.join(missing)}")

        return IngestionReport(
            datasets=[self._summarize(dataset) for dataset in loaded.values()],
            relationships=self._check_relationships(loaded),
        )

    @staticmethod
    def _summarize(dataset: LoadedDataset) -> DatasetSummary:
        null_counts = {
            column.name: sum(row[column.name] is None for row in dataset.rows)
            for column in dataset.schema.columns
        }
        distinct_counts = {
            column.name: len({row[column.name] for row in dataset.rows})
            for column in dataset.schema.columns
        }
        return DatasetSummary(
            name=dataset.name,
            description=dataset.schema.description,
            source=str(dataset.source_path),
            row_count=dataset.row_count,
            columns=list(dataset.schema.column_names),
            null_counts=null_counts,
            distinct_counts=distinct_counts,
        )

    @staticmethod
    def _check_relationships(
        datasets: dict[str, LoadedDataset],
    ) -> list[RelationshipCheck]:
        checks = [
            (
                "products_to_competitors",
                "products",
                "competitor_id",
                "competitors",
                "competitor_id",
            ),
            (
                "quarterly_sales_to_competitors",
                "quarterly_sales",
                "competitor_id",
                "competitors",
                "competitor_id",
            ),
            (
                "pricing_to_competitors",
                "pricing_comparison",
                "company_name",
                "competitors",
                "company_name",
            ),
            (
                "market_news_to_competitors",
                "market_news",
                "company_name",
                "competitors",
                "company_name",
            ),
        ]
        results: list[RelationshipCheck] = []
        for name, from_name, from_column, to_name, to_column in checks:
            source_values = {row[from_column] for row in datasets[from_name].rows}
            target_values = {row[to_column] for row in datasets[to_name].rows}
            matched = sum(value in target_values for value in source_values)
            unmatched = len(source_values) - matched
            results.append(
                RelationshipCheck(
                    name=name,
                    from_dataset=from_name,
                    from_column=from_column,
                    to_dataset=to_name,
                    to_column=to_column,
                    matched=matched,
                    unmatched=unmatched,
                    status="ok" if unmatched == 0 else "warning",
                )
            )
        return results
