"""Reusable source loaders for CSV files and SQLite tables."""

from __future__ import annotations

import csv
import sqlite3
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

from .schemas import DatasetSchema


class DataValidationError(ValueError):
    """Raised when a dataset does not conform to its declared schema."""


@dataclass(frozen=True)
class LoadedDataset:
    """Validated rows loaded from one CSV source."""

    name: str
    source_path: Path
    schema: DatasetSchema
    rows: tuple[dict[str, Any], ...]

    @property
    def row_count(self) -> int:
        return len(self.rows)


class CSVLoader:
    """Read and validate a CSV file against a ``DatasetSchema``."""

    def load(self, path: Path, schema: DatasetSchema) -> LoadedDataset:
        if not path.exists():
            raise FileNotFoundError(f"Dataset not found: {path}")

        with path.open("r", encoding="utf-8-sig", newline="") as source:
            reader = csv.DictReader(source)
            actual_columns = tuple(reader.fieldnames or ())
            expected_columns = schema.column_names
            if actual_columns != expected_columns:
                raise DataValidationError(
                    f"{path.name}: expected columns {expected_columns}, "
                    f"but found {actual_columns}"
                )

            rows: list[dict[str, Any]] = []
            for row_number, raw_row in enumerate(reader, start=2):
                try:
                    rows.append(self._coerce_row(raw_row, schema))
                except (TypeError, ValueError) as exc:
                    raise DataValidationError(
                        f"{path.name}:{row_number}: invalid value: {exc}"
                    ) from exc

        self._validate_primary_key(rows, schema, path)
        return LoadedDataset(path.stem, path, schema, tuple(rows))

    @staticmethod
    def _coerce_row(raw_row: dict[str, str | None], schema: DatasetSchema) -> dict[str, Any]:
        converted: dict[str, Any] = {}
        for column in schema.columns:
            raw_value = raw_row.get(column.name)
            if raw_value is None or not raw_value.strip():
                if not column.nullable:
                    raise ValueError(f"{column.name} is required")
                converted[column.name] = None
            else:
                converted[column.name] = column.coerce(raw_value)
        return converted

    @staticmethod
    def _validate_primary_key(
        rows: list[dict[str, Any]], schema: DatasetSchema, path: Path
    ) -> None:
        if schema.primary_key is None:
            return
        values = [row[schema.primary_key] for row in rows]
        if len(values) != len(set(values)):
            raise DataValidationError(f"{path.name}: duplicate {schema.primary_key} values")


class SQLiteLoader:
    """Create and query SQLite tables populated from validated datasets."""

    def __init__(self, database_url: str) -> None:
        self.database_url = database_url
        self.database_path = self._path_from_url(database_url)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)

    def connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    def replace_table(self, dataset: LoadedDataset) -> None:
        columns = ", ".join(
            f'"{column.name}" {column.sqlite_type}' for column in dataset.schema.columns
        )
        primary_key = dataset.schema.primary_key
        primary_key_sql = f', PRIMARY KEY ("{primary_key}")' if primary_key else ""
        placeholders = ", ".join("?" for _ in dataset.schema.columns)
        column_names = ", ".join(f'"{column.name}"' for column in dataset.schema.columns)

        with self.connect() as connection:
            connection.execute(f'DROP TABLE IF EXISTS "{dataset.name}"')
            connection.execute(
                f'CREATE TABLE "{dataset.name}" ({columns}{primary_key_sql})'
            )
            connection.executemany(
                f'INSERT INTO "{dataset.name}" ({column_names}) VALUES ({placeholders})',
                [
                    tuple(self._sqlite_value(row[column.name]) for column in dataset.schema.columns)
                    for row in dataset.rows
                ],
            )
            connection.commit()

    def fetch_all(self, table_name: str) -> list[dict[str, Any]]:
        with self.connect() as connection:
            rows = connection.execute(f'SELECT * FROM "{table_name}"').fetchall()
            return [dict(row) for row in rows]

    @staticmethod
    def _path_from_url(database_url: str) -> Path:
        prefix = "sqlite:///"
        if not database_url.startswith(prefix):
            raise ValueError("Only sqlite:/// database URLs are supported")
        path = Path(database_url[len(prefix) :])
        return path if path.is_absolute() else Path.cwd() / path

    @staticmethod
    def _sqlite_value(value: Any) -> Any:
        return value.isoformat() if isinstance(value, date) else value


def iter_csv_files(directory: Path) -> Iterator[Path]:
    """Yield CSV files in deterministic name order."""
    yield from sorted(directory.glob("*.csv"), key=lambda path: path.name.lower())
