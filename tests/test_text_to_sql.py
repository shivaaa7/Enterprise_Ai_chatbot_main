import pytest
from sqlalchemy import create_engine, text

from research_assistant.models import SQLQuery
from research_assistant.text_to_sql import (
    SQLExecutionError,
    SQLValidationError,
    TextToSQLService,
)


class FakeSQLGenerator:
    def generate(self, question: str, schema: str) -> SQLQuery:
        assert question == "Which product has the highest price?"
        assert "products" in schema
        return SQLQuery(
            query="SELECT name, price FROM products ORDER BY price DESC LIMIT 1",
            purpose="Find the highest-priced product",
        )


def create_database():
    engine = create_engine("sqlite+pysqlite:///:memory:", future=True)
    with engine.begin() as connection:
        connection.execute(
            text("CREATE TABLE products (name TEXT NOT NULL, price INTEGER NOT NULL)")
        )
        connection.execute(
            text("INSERT INTO products (name, price) VALUES (:name, :price)"),
            [{"name": "Basic", "price": 10}, {"name": "Enterprise", "price": 100}],
        )
    return engine


def test_text_to_sql_workflow_returns_pydantic_output():
    service = TextToSQLService(create_database(), FakeSQLGenerator())

    response = service.run("Which product has the highest price?")

    assert response.question == "Which product has the highest price?"
    assert response.result.rows == [{"name": "Enterprise", "price": 100}]
    assert response.result.row_count == 1


@pytest.mark.parametrize("command", ["DROP", "DELETE", "ALTER", "UPDATE", "INSERT", "TRUNCATE"])
def test_validator_blocks_mutating_commands(command: str):
    service = TextToSQLService(create_database(), FakeSQLGenerator())

    with pytest.raises(SQLValidationError, match="forbidden SQL command"):
        service.execute(f"SELECT 1; {command} products")


def test_validator_rejects_cte_comments_and_multiple_statements():
    service = TextToSQLService(create_database(), FakeSQLGenerator())

    for query in (
        "WITH products AS (SELECT 1) SELECT * FROM products",
        "SELECT 1 -- DROP TABLE products",
        "SELECT 1; SELECT 2",
    ):
        with pytest.raises(SQLValidationError):
            service.execute(query)


def test_parameters_are_bound_and_values_are_serialized():
    service = TextToSQLService(create_database(), FakeSQLGenerator())

    result = service.execute(
        SQLQuery(
            query="SELECT name FROM products WHERE price > :minimum",
            parameters={"minimum": 50},
            purpose="Filter products by price",
        )
    )

    assert result.rows == [{"name": "Enterprise"}]


def test_validator_rejects_side_effecting_select_functions():
    service = TextToSQLService(create_database(), FakeSQLGenerator())

    for query in (
        "SELECT load_extension('malicious')",
        "SELECT writefile('/tmp/export', 'sensitive')",
        "SELECT readfile('/etc/passwd')",
    ):
        with pytest.raises(SQLValidationError, match="unsafe SQL function"):
            service.execute(query)


def test_generated_sql_requires_bound_string_literals():
    class InlineLiteralGenerator:
        def generate(self, question: str, schema: str) -> SQLQuery:
            return SQLQuery(
                query="SELECT name FROM products WHERE name = 'Enterprise'",
                purpose="Filter by user-provided product name",
            )

    service = TextToSQLService(create_database(), InlineLiteralGenerator())

    with pytest.raises(SQLValidationError, match="named bind parameters"):
        service.generate("Find Enterprise")


def test_max_rows_is_enforced():
    service = TextToSQLService(create_database(), FakeSQLGenerator(), max_rows=1)

    with pytest.raises(SQLExecutionError, match="maximum of 1 rows"):
        service.execute("SELECT name FROM products")
