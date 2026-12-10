"""Read-only introspection for pre-built SQLite databases such as ``sales.db``.

Unlike ``SQLiteLoader`` in ``loaders.py`` (which creates/replaces tables from
validated CSV datasets), this module never mutates the database. It is a
reusable profiling loader for databases that already exist on disk.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ColumnInfo:
    """One column definition reported by ``PRAGMA table_info``."""

    name: str
    declared_type: str
    not_null: bool
    primary_key: bool


@dataclass(frozen=True)
class TableProfile:
    """Schema and row-count summary for one table."""

    name: str
    columns: tuple[ColumnInfo, ...]
    row_count: int


@dataclass(frozen=True)
class SQLiteDatabaseProfile:
    """Full read-only profile of a SQLite database file."""

    source_path: str
    tables: tuple[TableProfile, ...]


class SQLiteDatabaseInspector:
    """Read-only introspection over an existing SQLite database file."""

    def __init__(self, database_path: str | Path) -> None:
        self.database_path = Path(database_path)
        if not self.database_path.is_file():
            raise FileNotFoundError(f"SQLite database not found: {self.database_path}")

    def connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(f"file:{self.database_path.as_posix()}?mode=ro", uri=True)
        connection.row_factory = sqlite3.Row
        return connection

    def table_names(self) -> tuple[str, ...]:
        with self.connect() as connection:
            rows = connection.execute(
                "SELECT name FROM sqlite_master "
                "WHERE type = 'table' AND name NOT LIKE 'sqlite_%' "
                "ORDER BY name"
            ).fetchall()
        return tuple(row["name"] for row in rows)

    def table_columns(self, table_name: str) -> tuple[ColumnInfo, ...]:
        with self.connect() as connection:
            rows = connection.execute(f'PRAGMA table_info("{table_name}")').fetchall()
        return tuple(
            ColumnInfo(
                name=row["name"],
                declared_type=row["type"] or "",
                not_null=bool(row["notnull"]),
                primary_key=bool(row["pk"]),
            )
            for row in rows
        )

    def row_count(self, table_name: str) -> int:
        with self.connect() as connection:
            (count,) = connection.execute(f'SELECT COUNT(*) FROM "{table_name}"').fetchone()
        return int(count)

    def profile(self) -> SQLiteDatabaseProfile:
        tables = tuple(
            TableProfile(
                name=table_name,
                columns=self.table_columns(table_name),
                row_count=self.row_count(table_name),
            )
            for table_name in self.table_names()
        )
        return SQLiteDatabaseProfile(source_path=str(self.database_path), tables=tables)


def load_sqlite_database(path: str | Path) -> SQLiteDatabaseProfile:
    """Reusable convenience loader that profiles an existing SQLite database."""
    return SQLiteDatabaseInspector(path).profile()
