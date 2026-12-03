"""Tests for deterministic EChartsOptionBuilder across all 7 chart types."""

from __future__ import annotations

from app.schemas.sql import ChartSpec
from app.services.sql.chart_builder import EChartsOptionBuilder, infer_default_chart_spec


def test_bar_and_line_preserve_exact_numeric_values() -> None:
    builder = EChartsOptionBuilder()
    rows = [
        {"region": "华东", "total_amount": 8170000.0},
        {"region": "华南", "total_amount": 4930000.0},
        {"region": "华北", "total_amount": 5660000.0},
    ]
    spec = ChartSpec(
        chart_type="bar",
        title="大区销售额",
        x_field="region",
        y_fields=["total_amount"],
        unit="元",
        sort_by="total_amount",
        sort_order="desc",
    )
    final_spec, opt = builder.build(spec, ["region", "total_amount"], rows)
    assert final_spec.chart_type == "bar"
    assert opt["xAxis"]["data"] == ["华东", "华北", "华南"]
    assert opt["series"][0]["data"] == [8170000.0, 5660000.0, 4930000.0]

    line_spec = spec.model_copy(update={"chart_type": "line"})
    _, line_opt = builder.build(line_spec, ["region", "total_amount"], rows)
    assert line_opt["series"][0]["type"] == "line"
    assert line_opt["series"][0]["smooth"] is True


def test_stacked_bar_groups_by_series_field() -> None:
    builder = EChartsOptionBuilder()
    rows = [
        {"month": "2025-01", "region": "华东", "amount": 100},
        {"month": "2025-01", "region": "华南", "amount": 200},
        {"month": "2025-02", "region": "华东", "amount": 150},
    ]
    spec = ChartSpec(
        chart_type="stacked_bar",
        title="月度大区堆叠",
        x_field="month",
        y_fields=["amount"],
        series_field="region",
    )
    _, opt = builder.build(spec, ["month", "region", "amount"], rows)
    assert opt["xAxis"]["data"] == ["2025-01", "2025-02"]
    assert len(opt["series"]) == 2
    assert all(s["stack"] == "total" for s in opt["series"])


def test_pie_folds_tail_slices_over_eight() -> None:
    builder = EChartsOptionBuilder()
    rows = [{"cat": f"类别{i}", "val": float(100 - i * 5)} for i in range(10)]
    spec = ChartSpec(chart_type="pie", title="占比", x_field="cat", y_fields=["val"])
    _, opt = builder.build(spec, ["cat", "val"], rows)
    pie_data = opt["series"][0]["data"]
    assert len(pie_data) == 8
    assert pie_data[-1]["name"] == "其他"


def test_scatter_metric_card_and_empty_table_fallback() -> None:
    builder = EChartsOptionBuilder()

    # Scatter
    s_rows = [{"qty": 2, "amount": 240.0}, {"qty": 3, "amount": 350.0}]
    _, s_opt = builder.build(
        ChartSpec(chart_type="scatter", title="散点", x_field="qty", y_fields=["amount"]),
        ["qty", "amount"],
        s_rows,
    )
    assert s_opt["series"][0]["type"] == "scatter"
    assert s_opt["series"][0]["data"] == [[2.0, 240.0], [3.0, 350.0]]

    # Metric card
    m_rows = [{"total_sales": 19760000.0}]
    inferred = infer_default_chart_spec(["total_sales"], m_rows, title="总销售额")
    assert inferred.chart_type == "metric_card"
    _, m_opt = builder.build(inferred, ["total_sales"], m_rows)
    assert m_opt["type"] == "metric_card"
    assert m_opt["metrics"][0]["value"] == 19760000.0

    # Empty fallback to table
    empty_spec, empty_opt = builder.build(
        ChartSpec(chart_type="bar", title="空结果"),
        ["region", "amount"],
        [],
    )
    assert empty_spec.chart_type == "table"
    assert empty_opt["type"] == "table"
    assert empty_opt["row_count"] == 0
