"""Deterministic ECharts v5 option builder from ChartSpec and raw SQL result rows."""

from __future__ import annotations

from collections import OrderedDict
from typing import Any

from app.schemas.sql import ChartSpec


def _is_numeric(value: Any) -> bool:
    if isinstance(value, bool) or value is None:
        return False
    if isinstance(value, (int, float)):
        return True
    try:
        float(str(value))
        return True
    except (ValueError, TypeError):
        return False


def _to_float(value: Any) -> float:
    if value is None or isinstance(value, bool):
        return 0.0
    try:
        return float(value)
    except (ValueError, TypeError):
        return 0.0


def infer_default_chart_spec(
    columns: list[str],
    rows: list[dict[str, Any]],
    *,
    title: str = "数据查询结果",
    chart_hint: str | None = None,
) -> ChartSpec:
    """Fallback heuristic ChartSpec when LLM chart decision is omitted or invalid."""
    if not rows or not columns:
        return ChartSpec(chart_type="table", title=title, reason="无数据或缺少列信息，降级为表格")

    numeric_cols: list[str] = []
    categorical_cols: list[str] = []
    for col in columns:
        sample_vals = [r.get(col) for r in rows[:20] if r.get(col) is not None]
        if sample_vals and all(_is_numeric(v) for v in sample_vals):
            numeric_cols.append(col)
        else:
            categorical_cols.append(col)

    if chart_hint:
        x_field = categorical_cols[0] if categorical_cols else columns[0]
        y_fields = numeric_cols[:3] if numeric_cols else columns[1:2]
        return ChartSpec(
            chart_type=chart_hint,  # type: ignore[arg-type]
            title=title,
            x_field=x_field,
            y_fields=y_fields,
            reason=f"按用户指定使用 {chart_hint}",
        )

    if len(rows) == 1 and len(numeric_cols) >= 1 and len(categorical_cols) == 0:
        return ChartSpec(
            chart_type="metric_card",
            title=title,
            y_fields=numeric_cols[:4],
            reason="单行指标汇总，适合指标卡展示",
        )

    if not numeric_cols:
        return ChartSpec(chart_type="table", title=title, reason="无数值指标列，适合表格展示")

    x_field = categorical_cols[0] if categorical_cols else columns[0]
    lower_x = x_field.lower()
    if any(k in lower_x for k in ("date", "month", "year", "day", "quarter", "time", "日期", "月", "年")):
        ctype = "line"
        reason = "时间维度趋势，推荐折线图"
    elif len(categorical_cols) >= 2 and len(numeric_cols) == 1:
        ctype = "stacked_bar"
        reason = "双分类维度 + 单数值指标，推荐堆叠柱状图"
    elif len(rows) <= 6 and len(numeric_cols) == 1 and all(_to_float(r.get(numeric_cols[0])) >= 0 for r in rows):
        ctype = "bar"
        reason = "分类对比清晰，推荐柱状图"
    else:
        ctype = "bar"
        reason = "常规分类指标对比，推荐柱状图"

    series_field = categorical_cols[1] if (ctype == "stacked_bar" and len(categorical_cols) >= 2) else None
    return ChartSpec(
        chart_type=ctype,  # type: ignore[arg-type]
        title=title,
        x_field=x_field,
        y_fields=numeric_cols[:3],
        series_field=series_field,
        reason=reason,
    )


class EChartsOptionBuilder:
    """Deterministically constructs standard ECharts v5 option dicts without altering row data."""

    def build(
        self,
        spec: ChartSpec,
        columns: list[str],
        rows: list[dict[str, Any]],
    ) -> tuple[ChartSpec, dict[str, Any]]:
        if not rows or not columns:
            fallback = spec.model_copy(update={"chart_type": "table"})
            return fallback, self._build_table_option(fallback, columns, rows)

        # Normalize fields against actual columns
        col_set = set(columns)
        x_field = spec.x_field if spec.x_field in col_set else None
        y_fields = [c for c in spec.y_fields if c in col_set]
        series_field = spec.series_field if spec.series_field in col_set else None

        if not y_fields and spec.chart_type not in ("table",):
            inferred = infer_default_chart_spec(columns, rows, title=spec.title)
            x_field = x_field or inferred.x_field
            y_fields = inferred.y_fields
            series_field = series_field or inferred.series_field

        # Apply optional sort & top_n without modifying numeric values
        working_rows = list(rows)
        if spec.sort_by and spec.sort_by in col_set:
            reverse = spec.sort_order == "desc"
            working_rows.sort(
                key=lambda r: _to_float(r.get(spec.sort_by))
                if _is_numeric(r.get(spec.sort_by))
                else str(r.get(spec.sort_by) or ""),
                reverse=reverse,
            )
        if spec.top_n and len(working_rows) > spec.top_n:
            working_rows = working_rows[: spec.top_n]

        effective_spec = spec.model_copy(
            update={"x_field": x_field, "y_fields": y_fields, "series_field": series_field}
        )

        ctype = effective_spec.chart_type
        if ctype == "metric_card":
            return effective_spec, self._build_metric_card_option(effective_spec, columns, working_rows)
        if ctype == "table" or not y_fields:
            fallback = effective_spec.model_copy(update={"chart_type": "table"})
            return fallback, self._build_table_option(fallback, columns, working_rows)
        if ctype == "pie":
            return effective_spec, self._build_pie_option(effective_spec, working_rows)
        if ctype == "scatter":
            return effective_spec, self._build_scatter_option(effective_spec, columns, working_rows)
        if ctype == "stacked_bar":
            return effective_spec, self._build_stacked_bar_option(effective_spec, working_rows)
        if ctype == "line":
            return effective_spec, self._build_cartesian_option(effective_spec, working_rows, kind="line")
        return effective_spec, self._build_cartesian_option(effective_spec, working_rows, kind="bar")

    @staticmethod
    def _title_block(spec: ChartSpec) -> dict[str, Any]:
        block: dict[str, Any] = {"text": spec.title, "left": "center"}
        if spec.subtitle:
            block["subtext"] = spec.subtitle
        return block

    def _build_cartesian_option(
        self,
        spec: ChartSpec,
        rows: list[dict[str, Any]],
        *,
        kind: str,
    ) -> dict[str, Any]:
        x_field = spec.x_field or next(iter(rows[0].keys()))
        x_labels = [str(r.get(x_field, "")) for r in rows]

        series: list[dict[str, Any]] = []
        if spec.series_field and len(spec.y_fields) == 1:
            y_field = spec.y_fields[0]
            x_unique = list(OrderedDict.fromkeys(x_labels))
            groups: dict[str, dict[str, float]] = {}
            for r in rows:
                g = str(r.get(spec.series_field, "未分类"))
                xv = str(r.get(x_field, ""))
                groups.setdefault(g, {})[xv] = groups.get(g, {}).get(xv, 0.0) + _to_float(r.get(y_field))
            x_labels = x_unique
            for gname, mapping in groups.items():
                item: dict[str, Any] = {
                    "name": gname,
                    "type": kind,
                    "data": [mapping.get(xv, 0.0) for xv in x_labels],
                }
                if kind == "line":
                    item["smooth"] = True
                series.append(item)
        else:
            for yf in spec.y_fields:
                item = {
                    "name": yf,
                    "type": kind,
                    "data": [_to_float(r.get(yf)) for r in rows],
                }
                if kind == "line":
                    item["smooth"] = True
                else:
                    item["barMaxWidth"] = 48
                series.append(item)

        return {
            "title": self._title_block(spec),
            "tooltip": {"trigger": "axis"},
            "legend": {"bottom": 0},
            "grid": {"left": "4%", "right": "4%", "bottom": 42, "top": 56, "containLabel": True},
            "xAxis": {
                "type": "category",
                "data": x_labels,
                "axisLabel": {"rotate": 25 if len(x_labels) > 6 else 0},
            },
            "yAxis": {
                "type": "value",
                "name": spec.unit or "",
            },
            "series": series,
        }

    def _build_stacked_bar_option(
        self,
        spec: ChartSpec,
        rows: list[dict[str, Any]],
    ) -> dict[str, Any]:
        option = self._build_cartesian_option(spec, rows, kind="bar")
        for s in option["series"]:
            s["stack"] = "total"
            s["emphasis"] = {"focus": "series"}
        return option

    def _build_pie_option(
        self,
        spec: ChartSpec,
        rows: list[dict[str, Any]],
    ) -> dict[str, Any]:
        x_field = spec.x_field or next(iter(rows[0].keys()))
        y_field = spec.y_fields[0]
        items = [
            {"name": str(r.get(x_field, "未知")), "value": max(0.0, _to_float(r.get(y_field)))}
            for r in rows
        ]
        items.sort(key=lambda x: x["value"], reverse=True)
        # Keep pie readable by folding tail slices beyond top 8 into "其他"
        if len(items) > 8:
            top = items[:7]
            other_val = round(sum(i["value"] for i in items[7:]), 4)
            top.append({"name": "其他", "value": other_val})
            items = top

        return {
            "title": self._title_block(spec),
            "tooltip": {"trigger": "item", "formatter": "{b}: {c} ({d}%)"},
            "legend": {"bottom": 0, "type": "scroll"},
            "series": [
                {
                    "name": y_field,
                    "type": "pie",
                    "radius": ["35%", "65%"],
                    "center": ["50%", "48%"],
                    "data": items,
                    "label": {"formatter": "{b}: {d}%"},
                }
            ],
        }

    def _build_scatter_option(
        self,
        spec: ChartSpec,
        columns: list[str],
        rows: list[dict[str, Any]],
    ) -> dict[str, Any]:
        x_field = spec.x_field if (spec.x_field and _is_numeric(rows[0].get(spec.x_field))) else None
        y_field = spec.y_fields[0]
        if not x_field:
            other_nums = [c for c in columns if c != y_field and _is_numeric(rows[0].get(c))]
            x_field = other_nums[0] if other_nums else y_field

        data_points = [
            [_to_float(r.get(x_field)), _to_float(r.get(y_field))]
            for r in rows
        ]
        return {
            "title": self._title_block(spec),
            "tooltip": {"trigger": "item"},
            "grid": {"left": "5%", "right": "5%", "bottom": 40, "top": 56, "containLabel": True},
            "xAxis": {"type": "value", "name": x_field},
            "yAxis": {"type": "value", "name": y_field},
            "series": [
                {
                    "name": f"{x_field} vs {y_field}",
                    "type": "scatter",
                    "symbolSize": 12,
                    "data": data_points,
                }
            ],
        }

    def _build_metric_card_option(
        self,
        spec: ChartSpec,
        columns: list[str],
        rows: list[dict[str, Any]],
    ) -> dict[str, Any]:
        first = rows[0]
        fields = spec.y_fields or columns
        metrics = [
            {
                "label": f,
                "value": first.get(f),
                "unit": spec.unit or "",
            }
            for f in fields
        ]
        return {
            "type": "metric_card",
            "title": spec.title,
            "metrics": metrics,
        }

    @staticmethod
    def _build_table_option(
        spec: ChartSpec,
        columns: list[str],
        rows: list[dict[str, Any]],
    ) -> dict[str, Any]:
        return {
            "type": "table",
            "title": spec.title,
            "columns": columns,
            "row_count": len(rows),
        }
