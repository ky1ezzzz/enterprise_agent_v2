"""Text-to-SQL service with AST validation, error self-correction retries, ECharts building, and insights."""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from app.core.exceptions import SqlExecutionError, SqlValidationError
from app.middleware.context import record_audit_field
from app.schemas.sql import ChartSpec, ChartType, SqlQueryResponse
from app.services.sql.chart_builder import EChartsOptionBuilder, infer_default_chart_spec
from app.services.sql.database import MySqlDatabaseService
from app.services.sql.validator import ReadOnlySqlValidator

logger = logging.getLogger(__name__)


class GeneratedSqlOutput(BaseModel):
    sql: str = Field(..., description="单条合法的 MySQL 8.0 只读 SELECT 查询语句")
    explanation: str = Field(default="", description="查询逻辑简述")


class InsightAndChartOutput(BaseModel):
    chart_spec: ChartSpec
    insight: str = Field(..., description="基于真实查数结果的简洁中文业务洞察（含关键数字与结论）")


_SQL_SYSTEM_PROMPT = """你是资深企业 BI 数据分析师，精通 MySQL 8.0。
请严格根据提供的数据库表结构、字段注释和样例数据，将用户自然语言问题转换为一条准确的只读 SELECT 查询语句。

强制规则：
1. 只能生成单条 MySQL SELECT（或 WITH ... SELECT）只读查询，严禁任何写操作、DDL、系统库查询或分号多语句。
2. 所有表名和字段名必须严格来自提供的 Schema，不得臆造字段。
3. 销售额统计默认只统计 `status = 'completed'` 的订单（除非用户明确要求包含其他状态）；报销费用统计默认只统计 `status = 'approved'` 的记录。
4. 聚合查询请给出清晰可读的中文或英文别名（如 `region`、`total_amount`），并按合理顺序排序。
5. 结果行数不超过 {max_rows} 行。"""

_CHART_INSIGHT_SYSTEM_PROMPT = """你是企业 BI 可视化与数据分析专家。
根据用户问题、执行的 SQL 以及真实返回的查询结果样例，完成两项任务：
1. 决策最合适的 `chart_spec`（`chart_type` 仅限 bar/stacked_bar/line/pie/scatter/table/metric_card，字段名必须严格等于返回结果的列名）。
2. 撰写简洁专业的中文业务洞察 `insight`（必须严格基于返回的真实数值，不得编造未出现的数字）。"""


class TextToSqlService:
    """Orchestrates Schema lookup -> SQL generation -> AST validation -> MySQL execution (with retries) -> ECharts."""

    def __init__(
        self,
        *,
        llm: BaseChatModel,
        db_service: MySqlDatabaseService,
        validator: ReadOnlySqlValidator,
        chart_builder: EChartsOptionBuilder | None = None,
        max_retries: int = 2,
        max_rows: int = 200,
    ) -> None:
        self.llm = llm
        self.db_service = db_service
        self.validator = validator
        self.chart_builder = chart_builder or EChartsOptionBuilder()
        self.max_retries = max_retries
        self.max_rows = max_rows

    async def _generate_sql(
        self,
        *,
        question: str,
        schema_context: str,
        history_text: str = "",
        previous_sql: str | None = None,
        previous_error: str | None = None,
    ) -> GeneratedSqlOutput:
        structured_llm = self.llm.with_structured_output(GeneratedSqlOutput)
        user_parts = [
            f"### 数据库 Schema\n{schema_context}",
            f"### 对话历史\n{history_text or '（无）'}",
            f"### 用户问题\n{question}",
        ]
        if previous_sql and previous_error:
            user_parts.append(
                f"### 上一次生成的 SQL 执行/校验失败，请修正\n"
                f"失败 SQL:\n```sql\n{previous_sql}\n```\n"
                f"错误原因: {previous_error}"
            )
        messages = [
            SystemMessage(content=_SQL_SYSTEM_PROMPT.format(max_rows=self.max_rows)),
            HumanMessage(content="\n\n".join(user_parts)),
        ]
        result = await structured_llm.ainvoke(messages)
        if isinstance(result, GeneratedSqlOutput):
            return result
        return GeneratedSqlOutput.model_validate(result)

    async def _generate_chart_and_insight(
        self,
        *,
        question: str,
        sql: str,
        columns: list[str],
        rows: list[dict[str, Any]],
        chart_hint: ChartType | None = None,
    ) -> tuple[ChartSpec, str]:
        if not rows:
            spec = infer_default_chart_spec(columns, rows, title=question[:30], chart_hint=chart_hint)
            return spec, "查询执行成功，但未匹配到符合条件的数据记录。"

        try:
            structured_llm = self.llm.with_structured_output(InsightAndChartOutput)
            preview = json.dumps(rows[:20], ensure_ascii=False)
            hint_line = f"\n用户指定图表类型偏好：{chart_hint}" if chart_hint else ""
            messages = [
                SystemMessage(content=_CHART_INSIGHT_SYSTEM_PROMPT),
                HumanMessage(
                    content=(
                        f"用户问题：{question}{hint_line}\n"
                        f"执行 SQL：{sql}\n"
                        f"列名：{columns}\n"
                        f"总行数：{len(rows)}\n"
                        f"前 {min(len(rows), 20)} 行数据：\n{preview}"
                    )
                ),
            ]
            out = await structured_llm.ainvoke(messages)
            parsed = out if isinstance(out, InsightAndChartOutput) else InsightAndChartOutput.model_validate(out)
            spec = parsed.chart_spec
            if chart_hint:
                spec = spec.model_copy(update={"chart_type": chart_hint})
            return spec, parsed.insight
        except Exception as exc:
            logger.warning("Chart/insight LLM generation failed, using heuristic fallback: %s", exc)
            spec = infer_default_chart_spec(columns, rows, title=question[:30], chart_hint=chart_hint)
            return spec, f"已完成查询，共返回 {len(rows)} 条记录。"

    async def query_and_chart(
        self,
        question: str,
        *,
        history_text: str = "",
        chart_hint: ChartType | None = None,
    ) -> SqlQueryResponse:
        schema_context = await asyncio.to_thread(self.db_service.get_schema_context)

        last_sql: str | None = None
        last_error: str | None = None
        validated_sql: str = ""
        columns: list[str] = []
        rows: list[dict[str, Any]] = []
        truncated = False
        retries_used = 0

        for attempt in range(self.max_retries + 1):
            gen = await self._generate_sql(
                question=question,
                schema_context=schema_context,
                history_text=history_text,
                previous_sql=last_sql,
                previous_error=last_error,
            )
            last_sql = gen.sql
            try:
                validated = self.validator.validate(gen.sql)
                validated_sql = validated.sql
                columns, rows, truncated = await asyncio.to_thread(
                    self.db_service.execute_read_only,
                    validated_sql,
                    max_rows=self.max_rows,
                )
                retries_used = attempt
                break
            except (SqlValidationError, SqlExecutionError) as exc:
                last_error = exc.internal_detail
                logger.warning("SQL attempt %d/%d failed: %s", attempt + 1, self.max_retries + 1, last_error)
                if attempt >= self.max_retries:
                    record_audit_field(generated_sql=last_sql, sql_retried=attempt)
                    raise

        record_audit_field(generated_sql=validated_sql, sql_retried=retries_used)

        raw_spec, insight = await self._generate_chart_and_insight(
            question=question,
            sql=validated_sql,
            columns=columns,
            rows=rows,
            chart_hint=chart_hint,
        )
        final_spec, echarts_option = self.chart_builder.build(raw_spec, columns, rows)

        return SqlQueryResponse(
            question=question,
            sql=validated_sql,
            columns=columns,
            rows=rows,
            row_count=len(rows),
            truncated=truncated,
            retries=retries_used,
            chart_spec=final_spec,
            echarts_option=echarts_option,
            insight=insight,
        )
