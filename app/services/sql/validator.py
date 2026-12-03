"""Strict read-only MySQL SQL AST validator using sqlglot."""

from __future__ import annotations

import re
from dataclasses import dataclass

import sqlglot
from sqlglot import exp

from app.core.exceptions import SqlValidationError

_FORBIDDEN_EXPRESSIONS: tuple[type[exp.Expression], ...] = (
    exp.Insert,
    exp.Update,
    exp.Delete,
    exp.Drop,
    exp.Alter,
    exp.Create,
    exp.Command,
    exp.Merge,
    exp.Grant,
    exp.Revoke,
    exp.Commit,
    exp.Rollback,
    exp.Transaction,
    exp.Set,
    exp.Use,
    exp.Into,
    exp.LoadData,
    exp.Pragma,
)

_SYSTEM_SCHEMAS: frozenset[str] = frozenset(
    {"mysql", "information_schema", "performance_schema", "sys"}
)

_FORBIDDEN_RAW_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bINTO\s+(?:OUTFILE|DUMPFILE)\b", re.IGNORECASE),
    re.compile(r"\bLOAD_FILE\s*\(", re.IGNORECASE),
    re.compile(r"\bSLEEP\s*\(", re.IGNORECASE),
    re.compile(r"\bBENCHMARK\s*\(", re.IGNORECASE),
    re.compile(r"\bFOR\s+UPDATE\b", re.IGNORECASE),
    re.compile(r"\bLOCK\s+IN\s+SHARE\s+MODE\b", re.IGNORECASE),
)


@dataclass(frozen=True)
class ValidatedSql:
    sql: str
    tables: list[str]
    limit_applied: int


def _strip_markdown_fences(raw_sql: str) -> str:
    text = raw_sql.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return text.rstrip(";").strip()


class ReadOnlySqlValidator:
    """Validates and normalizes LLM-generated MySQL queries to strict single read-only SELECTs."""

    def __init__(
        self,
        *,
        allowed_tables: set[str] | None = None,
        max_rows: int = 200,
    ) -> None:
        self.allowed_tables = {t.lower() for t in (allowed_tables or set()) if t.strip()}
        self.max_rows = max_rows

    def validate(self, raw_sql: str) -> ValidatedSql:
        cleaned = _strip_markdown_fences(raw_sql)
        if not cleaned:
            raise SqlValidationError("生成的 SQL 为空", internal_detail="Empty SQL string")

        for pat in _FORBIDDEN_RAW_PATTERNS:
            if pat.search(cleaned):
                raise SqlValidationError(
                    "检测到不允许的 SQL 安全风险语句，已拦截",
                    internal_detail=f"Blocked by raw pattern: {pat.pattern}",
                )

        try:
            statements = sqlglot.parse(cleaned, read="mysql")
        except Exception as exc:
            raise SqlValidationError(
                "SQL 语法解析失败，无法执行",
                internal_detail=f"sqlglot parse error: {exc}",
            ) from exc

        non_empty = [s for s in statements if s is not None]
        if len(non_empty) != 1:
            raise SqlValidationError(
                "仅允许执行单条只读查询语句，已拦截多语句请求",
                internal_detail=f"Expected 1 statement, got {len(non_empty)}",
            )

        tree = non_empty[0]

        # Root must be SELECT or UNION/INTERSECT/EXCEPT (set operation of SELECTs)
        if not isinstance(tree, (exp.Select, exp.Union)):
            raise SqlValidationError(
                "仅允许执行只读 SELECT 查询语句，已拦截非查询操作",
                internal_detail=f"Disallowed root expression: {type(tree).__name__}",
            )

        # Recursively ensure no forbidden write/DDL/admin expressions exist anywhere in AST
        for node in tree.walk():
            if isinstance(node, _FORBIDDEN_EXPRESSIONS):
                raise SqlValidationError(
                    "检测到写操作或管理命令，只读安全校验已拦截",
                    internal_detail=f"Forbidden AST node: {type(node).__name__}",
                )

        # Collect referenced tables (excluding CTE aliases)
        cte_names = {
            cte.alias.lower()
            for cte in tree.find_all(exp.CTE)
            if cte.alias
        }
        tables: list[str] = []
        for tbl in tree.find_all(exp.Table):
            db_name = (tbl.db or "").lower()
            table_name = (tbl.name or "").lower()
            if db_name in _SYSTEM_SCHEMAS:
                raise SqlValidationError(
                    "禁止查询数据库系统元信息表",
                    internal_detail=f"Blocked system schema: {db_name}.{table_name}",
                )
            if table_name and table_name not in cte_names:
                if table_name not in tables:
                    tables.append(table_name)
                if self.allowed_tables and table_name not in self.allowed_tables:
                    raise SqlValidationError(
                        "查询引用了未授权的数据表，已拦截",
                        internal_detail=f"Table '{table_name}' not in allowlist {sorted(self.allowed_tables)}",
                    )

        # Enforce LIMIT <= max_rows
        limit_applied = self.max_rows
        limit_node = tree.args.get("limit")
        if isinstance(limit_node, exp.Limit) and isinstance(limit_node.expression, exp.Literal):
            try:
                requested = int(limit_node.expression.this)
                if requested <= 0:
                    limit_applied = self.max_rows
                    tree = tree.limit(self.max_rows)
                elif requested > self.max_rows:
                    limit_applied = self.max_rows
                    tree = tree.limit(self.max_rows)
                else:
                    limit_applied = requested
            except (ValueError, TypeError):
                tree = tree.limit(self.max_rows)
                limit_applied = self.max_rows
        else:
            tree = tree.limit(self.max_rows)
            limit_applied = self.max_rows

        final_sql = tree.sql(dialect="mysql")
        return ValidatedSql(sql=final_sql, tables=tables, limit_applied=limit_applied)
