"""Tests for ReadOnlySqlValidator (sqlglot AST read-only security guardrail)."""

from __future__ import annotations

import pytest

from app.core.exceptions import SqlValidationError
from app.services.sql.validator import ReadOnlySqlValidator


def test_allows_valid_select_and_auto_appends_limit() -> None:
    validator = ReadOnlySqlValidator(max_rows=50)
    res = validator.validate(
        "SELECT region, SUM(amount) AS total FROM sales_orders WHERE status = 'completed' GROUP BY region"
    )
    assert "LIMIT 50" in res.sql.upper()
    assert res.tables == ["sales_orders"]
    assert res.limit_applied == 50


def test_caps_excessive_limit_and_keeps_smaller_limit() -> None:
    validator = ReadOnlySqlValidator(max_rows=100)
    capped = validator.validate("SELECT * FROM sales_orders LIMIT 5000")
    assert capped.limit_applied == 100
    assert "LIMIT 100" in capped.sql.upper()

    kept = validator.validate("SELECT * FROM sales_orders LIMIT 10")
    assert kept.limit_applied == 10
    assert "LIMIT 10" in kept.sql.upper()


def test_allows_cte_and_union_select() -> None:
    validator = ReadOnlySqlValidator(allowed_tables={"sales_orders", "departments"}, max_rows=200)
    sql = """
    WITH dept_sales AS (
        SELECT department_id, SUM(amount) AS total FROM sales_orders GROUP BY department_id
    )
    SELECT d.name, ds.total FROM departments d JOIN dept_sales ds ON d.id = ds.department_id
    """
    res = validator.validate(sql)
    assert set(res.tables) == {"sales_orders", "departments"}


@pytest.mark.parametrize(
    "bad_sql",
    [
        "DELETE FROM sales_orders WHERE id = 1",
        "UPDATE sales_orders SET amount = 0",
        "INSERT INTO departments (name, region) VALUES ('x', 'y')",
        "DROP TABLE sales_orders",
        "ALTER TABLE sales_orders ADD COLUMN x INT",
        "SELECT * FROM sales_orders; DROP TABLE departments",
        "SELECT * FROM mysql.user",
        "SELECT * FROM information_schema.tables",
        "SELECT * FROM sales_orders INTO OUTFILE '/tmp/dump.csv'",
        "SELECT SLEEP(10)",
        "SELECT * FROM sales_orders FOR UPDATE",
    ],
)
def test_blocks_unsafe_sql(bad_sql: str) -> None:
    validator = ReadOnlySqlValidator(max_rows=200)
    with pytest.raises(SqlValidationError):
        validator.validate(bad_sql)


def test_enforces_table_allowlist() -> None:
    validator = ReadOnlySqlValidator(allowed_tables={"sales_orders"}, max_rows=200)
    with pytest.raises(SqlValidationError):
        validator.validate("SELECT * FROM employees")
