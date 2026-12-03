"""Read-only MySQL connection pool, TTL-cached schema introspection, and JSON-safe query execution."""

from __future__ import annotations

import logging
import time
from datetime import date, datetime
from decimal import Decimal
from typing import Any

from sqlalchemy import create_engine, inspect, text
from sqlalchemy.engine import Engine

from app.core.exceptions import SqlExecutionError

logger = logging.getLogger(__name__)


def _serialize_cell(value: Any) -> Any:
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, (bytes, bytearray)):
        return value.decode("utf-8", errors="replace")
    return value


class MySqlDatabaseService:
    """Executes read-only queries and caches table DDL/comments/sample rows for Text-to-SQL."""

    def __init__(
        self,
        *,
        dsn: str,
        allowed_tables: set[str] | None = None,
        query_timeout_seconds: int = 15,
        schema_cache_ttl_seconds: int = 300,
        engine: Engine | None = None,
    ) -> None:
        self.dsn = dsn
        self.allowed_tables = {t.lower() for t in (allowed_tables or set()) if t.strip()}
        self.query_timeout_seconds = query_timeout_seconds
        self.schema_cache_ttl_seconds = schema_cache_ttl_seconds
        self._engine: Engine | None = engine
        self._schema_cache: str | None = None
        self._schema_cached_at: float = 0.0

    def get_engine(self) -> Engine:
        if self._engine is None:
            connect_args: dict[str, Any] = {}
            if self.dsn.startswith("mysql"):
                connect_args = {
                    "connect_timeout": min(self.query_timeout_seconds, 10),
                    "read_timeout": self.query_timeout_seconds,
                    "write_timeout": self.query_timeout_seconds,
                }
            self._engine = create_engine(
                self.dsn,
                pool_pre_ping=True,
                pool_recycle=1800,
                pool_size=5,
                max_overflow=10,
                connect_args=connect_args,
            )
        return self._engine

    def get_schema_context(self, *, force_refresh: bool = False) -> str:
        """Return formatted schema metadata (tables, comments, columns, 3 sample rows) with TTL cache."""
        now = time.monotonic()
        if (
            not force_refresh
            and self._schema_cache is not None
            and (now - self._schema_cached_at) < self.schema_cache_ttl_seconds
        ):
            return self._schema_cache

        engine = self.get_engine()
        inspector = inspect(engine)
        table_names = sorted(inspector.get_table_names())
        if self.allowed_tables:
            table_names = [t for t in table_names if t.lower() in self.allowed_tables]

        parts: list[str] = []
        with engine.connect() as conn:
            for table in table_names:
                try:
                    t_comment = (inspector.get_table_comment(table) or {}).get("text") or ""
                except Exception:
                    t_comment = ""
                cols = inspector.get_columns(table)
                col_lines = []
                for col in cols:
                    cname = col["name"]
                    ctype = str(col["type"])
                    ccomment = col.get("comment") or ""
                    suffix = f" -- {ccomment}" if ccomment else ""
                    col_lines.append(f"  - {cname} ({ctype}){suffix}")

                sample_lines: list[str] = []
                try:
                    res = conn.execute(text(f"SELECT * FROM `{table}` LIMIT 3"))
                    keys = list(res.keys())
                    for row in res.fetchall():
                        row_dict = {k: _serialize_cell(v) for k, v in zip(keys, row, strict=True)}
                        sample_lines.append(f"    {row_dict}")
                except Exception as exc:
                    logger.debug("Sample fetch skipped for %s: %s", table, exc)

                header = f"表名: {table}" + (f" ({t_comment})" if t_comment else "")
                block = [header, "字段:", *col_lines]
                if sample_lines:
                    block.append("样例数据:")
                    block.extend(sample_lines)
                parts.append("\n".join(block))

        self._schema_cache = "\n\n".join(parts)
        self._schema_cached_at = now
        return self._schema_cache

    def execute_read_only(self, sql: str, *, max_rows: int = 200) -> tuple[list[str], list[dict[str, Any]], bool]:
        """Execute validated SELECT SQL and return (columns, rows, truncated)."""
        engine = self.get_engine()
        try:
            with engine.connect() as conn:
                result = conn.execute(text(sql))
                columns = list(result.keys())
                raw_rows = result.fetchmany(max_rows + 1)
                truncated = len(raw_rows) > max_rows
                rows = [
                    {col: _serialize_cell(val) for col, val in zip(columns, row, strict=True)}
                    for row in raw_rows[:max_rows]
                ]
                return columns, rows, truncated
        except Exception as exc:
            raise SqlExecutionError(
                public_message="数据查询执行失败，请检查统计维度或时间范围后重试",
                internal_detail=f"SQL execution error: {exc}",
            ) from exc

    def health_check(self) -> dict[str, Any]:
        try:
            engine = self.get_engine()
            with engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            return {"status": "ok"}
        except Exception as exc:
            return {"status": "error", "detail": str(exc)[:120]}

    def dispose(self) -> None:
        if self._engine is not None:
            self._engine.dispose()
            self._engine = None
