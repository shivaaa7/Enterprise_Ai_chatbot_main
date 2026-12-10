"""Safe Text-to-SQL generation, validation, and execution with SQLAlchemy."""

from __future__ import annotations

import time as time_module
from datetime import date, datetime, time
from decimal import Decimal
from typing import Protocol

from langchain_openai import ChatOpenAI
from pydantic import SecretStr
from sqlalchemy import Engine, create_engine, inspect, text
from sqlalchemy.exc import SQLAlchemyError

from research_assistant.config.settings import get_settings
from research_assistant.logger import get_logger, log_event
from research_assistant.models import SQLQuery, SQLResult, TextToSQLResponse

LOGGER = get_logger("text_to_sql")


class SQLGenerationError(RuntimeError):
    """Raised when the SQL generator cannot produce a valid query."""


class SQLValidationError(ValueError):
    """Raised when generated SQL is not a permitted read-only query."""


class SQLExecutionError(RuntimeError):
    """Raised when a validated query cannot be executed."""


class SQLGenerator(Protocol):
    """Interface implemented by SQL generation providers."""

    def generate(self, question: str, schema: str) -> SQLQuery:
        """Generate a structured SQL query for a question and schema."""


class SQLValidator:
    """Validate SQL as one read-only SELECT statement."""

    _forbidden = {"DROP", "DELETE", "ALTER", "UPDATE", "INSERT", "TRUNCATE"}
    _unsafe_functions = {"LOAD_EXTENSION", "READFILE", "WRITEFILE"}
    _allowed_first_keyword = "SELECT"

    def validate(self, query: SQLQuery | str, *, purpose: str = "") -> SQLQuery:
        """Return a validated query or raise ``SQLValidationError``.

        Comments and multiple statements are rejected deliberately. This avoids
        command-obfuscation and stacked-query bypasses before SQLAlchemy executes
        the statement.
        """
        try:
            if isinstance(query, str):
                query = SQLQuery(query=query, purpose=purpose or "Generated research query")
            self._validate_text(query.query)
        except ValueError as error:
            raise SQLValidationError(str(error)) from error
        return query

    def _validate_text(self, query: str) -> None:
        tokens = _sql_tokens(query)
        if not tokens:
            raise ValueError("SQL query cannot be empty")
        if tokens[0] != self._allowed_first_keyword:
            raise ValueError("only SELECT statements are allowed")
        forbidden = self._forbidden.intersection(tokens)
        if forbidden:
            commands = ", ".join(sorted(forbidden))
            raise ValueError(f"forbidden SQL command(s): {commands}")
        unsafe_functions = self._unsafe_functions.intersection(tokens)
        if unsafe_functions:
            functions = ", ".join(sorted(unsafe_functions))
            raise ValueError(f"unsafe SQL function(s): {functions}")


def _sql_tokens(query: str) -> list[str]:
    """Extract SQL keywords outside literals and reject unsafe syntax."""
    tokens: list[str] = []
    index = 0
    length = len(query)
    while index < length:
        character = query[index]
        if character.isspace():
            index += 1
            continue
        if query.startswith("--", index) or query.startswith("/*", index):
            raise ValueError("SQL comments are not permitted")
        if character in "'\"`":
            index = _skip_quoted(query, index, character)
            continue
        if character == "[":
            index = _skip_bracket_identifier(query, index)
            continue
        if character == ";":
            if query[index + 1 :].strip():
                raise ValueError("multiple SQL statements are not permitted")
            index += 1
            continue
        if character.isalpha() or character == "_":
            end = index + 1
            while end < length and (query[end].isalnum() or query[end] == "_"):
                end += 1
            tokens.append(query[index:end].upper())
            index = end
            continue
        index += 1
    return tokens


def _skip_quoted(query: str, start: int, quote: str) -> int:
    index = start + 1
    while index < len(query):
        if query[index] == quote:
            if index + 1 < len(query) and query[index + 1] == quote:
                index += 2
                continue
            return index + 1
        index += 1
    raise ValueError("unterminated SQL string or quoted identifier")


def _skip_bracket_identifier(query: str, start: int) -> int:
    end = query.find("]", start + 1)
    if end == -1:
        raise ValueError("unterminated bracket-quoted identifier")
    return end + 1


class OpenAISQLGenerator:
    """Generate structured read-only SQL using an OpenAI chat model."""

    def __init__(self, model: str | None = None, api_key: str | None = None) -> None:
        settings = get_settings()
        resolved_key = api_key or settings.openai_api_key.get_secret_value()
        client = ChatOpenAI(
            model=model or settings.openai_model,
            temperature=0,
            api_key=SecretStr(resolved_key),
        )
        self._structured_client = client.with_structured_output(
            SQLQuery, method="function_calling"
        )

    def generate(self, question: str, schema: str) -> SQLQuery:
        prompt = (
            "Generate one safe, read-only SQL query for the user's question. "
            "Use only SELECT; never use CTEs, DDL, DML, comments, or multiple statements. "
            "Use named bind parameters for user-provided values. Return the query's purpose.\n\n"
            f"Database schema:\n{schema}\n\nUser question:\n{question}"
        )
        try:
            generated = self._structured_client.invoke(prompt)
            return SQLQuery.model_validate(generated)
        except Exception as error:
            raise SQLGenerationError("OpenAI SQL generation failed") from error


class TextToSQLService:
    """Coordinate question, generation, validation, execution, and output."""

    def __init__(
        self,
        engine: Engine,
        generator: SQLGenerator,
        validator: SQLValidator | None = None,
        max_rows: int = 1_000,
    ) -> None:
        if max_rows < 1:
            raise ValueError("max_rows must be greater than zero")
        self._engine = engine
        self._generator = generator
        self._validator = validator or SQLValidator()
        self._max_rows = max_rows

    def schema_description(self) -> str:
        """Return the available tables and columns for SQL generation."""
        database_inspector = inspect(self._engine)
        tables: list[str] = []
        for table_name in database_inspector.get_table_names():
            columns = database_inspector.get_columns(table_name)
            column_names = ", ".join(str(column["name"]) for column in columns)
            tables.append(f"{table_name}({column_names})")
        return "\n".join(tables) or "No tables are available."

    def generate(self, question: str) -> SQLQuery:
        """Generate and validate SQL without executing it."""
        if not question.strip():
            raise SQLGenerationError("question cannot be empty")
        generated = self._generator.generate(question.strip(), self.schema_description())
        validated = self._validator.validate(generated)
        if "'" in validated.query:
            raise SQLValidationError(
                "generated SQL must use named bind parameters instead of string literals"
            )
        return validated

    def execute(self, query: SQLQuery | str, *, purpose: str = "") -> SQLResult:
        """Validate and execute a query, returning a bounded Pydantic result."""
        started = time_module.perf_counter()
        log_event(LOGGER, "sql.execution.started")
        try:
            validated = self._validator.validate(query, purpose=purpose)
            with self._engine.connect() as connection:
                if self._engine.dialect.name == "sqlite":
                    connection.exec_driver_sql("PRAGMA query_only = ON")
                result = connection.execute(text(validated.query), validated.parameters)
                rows = result.mappings().fetchmany(self._max_rows + 1)
                if len(rows) > self._max_rows:
                    raise SQLExecutionError(
                        f"query returned more than the maximum of {self._max_rows} rows "
                        f"(likely an unintended cross-join or missing filter); "
                        f"generated query: {validated.query[:500]}"
                    )
                columns = [str(column) for column in result.keys()]
                serialized_rows = [
                    {str(key): _serialize_scalar(value) for key, value in row.items()}
                    for row in rows
                ]
        except SQLExecutionError as error:
            log_event(
                LOGGER,
                "sql.execution.failed",
                error_type=type(error).__name__,
                duration_ms=round((time_module.perf_counter() - started) * 1000, 2),
            )
            raise
        except SQLValidationError as error:
            log_event(
                LOGGER,
                "sql.execution.rejected",
                error_type=type(error).__name__,
                duration_ms=round((time_module.perf_counter() - started) * 1000, 2),
            )
            raise
        except SQLAlchemyError as error:
            log_event(
                LOGGER,
                "sql.execution.failed",
                error_type=type(error).__name__,
                duration_ms=round((time_module.perf_counter() - started) * 1000, 2),
            )
            raise SQLExecutionError("validated SQL execution failed") from error
        log_event(
            LOGGER,
            "sql.execution.completed",
            row_count=len(serialized_rows),
            duration_ms=round((time_module.perf_counter() - started) * 1000, 2),
        )
        return SQLResult(
            columns=columns,
            rows=serialized_rows,
            row_count=len(serialized_rows),
            query=validated,
        )

    def run(self, question: str) -> TextToSQLResponse:
        """Execute the complete Text-to-SQL workflow."""
        query = self.generate(question)
        result = self.execute(query)
        return TextToSQLResponse(question=question.strip(), sql_query=query, result=result)


def _serialize_scalar(value: object) -> str | int | float | bool | None:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, (datetime, date, time)):
        return value.isoformat()
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, bytes):
        return value.hex()
    return str(value)


def create_text_to_sql_service(
    database_url: str | None = None,
    *,
    generator: SQLGenerator | None = None,
    max_rows: int = 1_000,
) -> TextToSQLService:
    """Create a configured Text-to-SQL service using SQLAlchemy."""
    settings = get_settings()
    engine = create_engine(database_url or settings.sqlite_database_url, future=True)
    return TextToSQLService(
        engine=engine,
        generator=generator or OpenAISQLGenerator(),
        max_rows=max_rows,
    )


__all__ = [
    "OpenAISQLGenerator",
    "SQLExecutionError",
    "SQLGenerationError",
    "SQLGenerator",
    "SQLValidationError",
    "SQLValidator",
    "TextToSQLService",
    "create_text_to_sql_service",
]
