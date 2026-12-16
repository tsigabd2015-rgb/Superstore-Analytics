"""Executive overview calculations and page behavior."""

from __future__ import annotations

from tests.optional_sample import optional_cleaned_sample
from datetime import date
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from dashboard.overview_data import (
    OverviewRangeError,
    build_overview,
    load_overview,
    order_date_bounds,
    overview_cache_key,
    slice_by_order_date,
)
from dashboard.state import ActiveDataset
from src.analytics.capabilities import detect_capabilities

APP = Path(__file__).resolve().parents[1] / "dashboard" / "app.py"


def _frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "order_id": ["O1", "O1", "O2", "O3"],
            "order_date": pd.to_datetime(
                ["2026-01-01 09:00", "2026-01-10", "2026-02-01", None],
                format="mixed",
            ),
            "sales": [10.0, 30.0, 20.0, 5.0],
            "profit": [2.0, -4.0, 5.0, 1.0],
            "category": ["Furniture", "Furniture", "Office", "Furniture"],
            "region": ["West", "West", "East", None],
            "product_name": ["Chair", "Chair", "Paper", "Chair"],
            "customer_id": ["C1", "C1", "C2", "C1"],
        }
    )


def _kpi(model, label: str):
    return next(item for item in (*model.kpis, *model.secondary) if item.label == label)


def _titles(model) -> set[str]:
    titles = {model.trend.title} if model.trend is not None else set()
    titles.update(chart.title for chart in model.charts)
    return titles


def test_full_dataset_kpis_use_aggregate_margin_and_unique_orders() -> None:
    frame = _frame()
    before = frame.copy()
    start, end = order_date_bounds(frame)
    assert (start, end) == (date(2026, 1, 1), date(2026, 2, 1))
    model = build_overview(frame, start, end, "month")
    assert _kpi(model, "Total Sales").value == "$60.00"
    assert _kpi(model, "Total Profit").value == "$3.00"
    assert _kpi(model, "Profit Margin").value == "5.0%"
    assert _kpi(model, "Profit Margin").note == (
        "Profit margin = Recorded profit divided by sales on the same lines. "
        "Lines with no recorded profit stay out of both figures and are not treated as zero profit. "
        "A recorded profit of zero remains in the margin. "
        "Total sales can include lines whose profit is missing. Recorded profit does not, "
        "so the margin can cover fewer lines than total sales."
    )
    assert _kpi(model, "Total Orders").value == "2"
    assert _kpi(model, "Average Order Value").value == "$30.00"
    assert _kpi(model, "Average Order Value").note == "Average order value = Total sales / Distinct orders."
    assert _kpi(model, "Average Discount").available is False
    assert _kpi(model, "Total Order Lines") not in model.kpis
    assert _kpi(model, "Total Order Lines").value == "3"
    assert model.trend is not None
    assert model.trend.x == ("2026-01", "2026-02")
    assert model.trend.y == (40.0, 20.0)
    assert model.trend.y_format == "currency"
    assert model.profit_trend is not None
    assert model.profit_trend.y == (-2.0, 5.0)
    assert "Office has the highest category profit at $5.00" in (model.insight or "")
    assert "Furniture has the highest category sales at $40.00" in (model.insight or "")
    assert "West has the highest regional sales at $40.00" in (model.insight or "")
    assert "Sales and profit by category" in _titles(model)
    assert "Sales and profit by region" in _titles(model)
    assert "Sales by category" not in _titles(model)
    assert "Profit by category" not in _titles(model)
    category = next(chart for chart in model.charts if chart.title == "Sales and profit by category")
    assert category.y_secondary
    assert "Total Sales,$60.00" in model.summary_csv
    assert "Total Order Lines,3" in model.summary_csv
    assert "Top products by sales" in _titles(model)
    assert "Top customers by sales" in _titles(model)
    assert any("no order date" in note for note in model.notes)
    pd.testing.assert_frame_equal(frame, before)


def test_date_filter_changes_results_and_rejects_a_reversed_range() -> None:
    frame = _frame()
    january = build_overview(frame, date(2026, 1, 1), date(2026, 1, 31), "day")
    assert _kpi(january, "Total Sales").value == "$40.00"
    assert _kpi(january, "Total Orders").value == "1"
    assert "Furniture leads category profit" in (january.insight or "")
    assert "Office" not in (january.insight or "")
    assert january.trend is not None
    assert january.trend.x == ("2026-01-01", "2026-01-10")
    single = build_overview(frame, date(2026, 1, 10), date(2026, 1, 10), "month")
    assert _kpi(single, "Total Sales").value == "$30.00"
    assert _kpi(single, "Total Order Lines").value == "1"
    with pytest.raises(OverviewRangeError):
        slice_by_order_date(frame, date(2026, 2, 1), date(2026, 1, 1))


def test_single_order_date_and_zero_sales() -> None:
    one_day = pd.DataFrame(
        {
            "order_date": pd.to_datetime(["2026-03-01", "2026-03-01"]),
            "sales": [4.0, 6.0],
            "order_id": ["A", "A"],
        }
    )
    bounds = order_date_bounds(one_day)
    assert bounds == (date(2026, 3, 1), date(2026, 3, 1))
    model = build_overview(one_day, bounds[0], bounds[1], "month")
    assert _kpi(model, "Total Sales").value == "$10.00"
    assert _kpi(model, "Total Orders").value == "1"
    assert _kpi(model, "Total Profit").available is False
    assert "not calculated from cost" in (_kpi(model, "Total Profit").note or "")
    zeros = pd.DataFrame(
        {
            "order_date": pd.to_datetime(["2026-03-01", "2026-03-02"]),
            "sales": [0.0, 0.0],
            "profit": [4.0, -4.0],
            "order_id": ["A", "B"],
        }
    )
    zero_model = build_overview(zeros, date(2026, 3, 1), date(2026, 3, 2), "month")
    assert _kpi(zero_model, "Total Sales").value == "$0.00"
    assert _kpi(zero_model, "Total Profit").value == "$0.00"
    assert _kpi(zero_model, "Profit Margin").available is False
    assert "zero" in (_kpi(zero_model, "Profit Margin").note or "")


def test_optional_charts_follow_the_columns_that_are_present() -> None:
    sales_only = pd.DataFrame(
        {"order_date": pd.to_datetime(["2026-01-01", "2026-01-02"]), "sales": [5.0, 7.0]}
    )
    before = sales_only.copy()
    model = build_overview(sales_only, date(2026, 1, 1), date(2026, 1, 2), "month")
    assert _kpi(model, "Total Sales").value == "$12.00"
    assert _kpi(model, "Total Orders").available is False
    assert "not counted as orders" in (_kpi(model, "Total Orders").note or "")
    assert _titles(model) == {"Sales trend"}
    assert any("Category is not in this dataset." in item for item in model.omitted)
    assert any("Region is not in this dataset." in item for item in model.omitted)
    assert any("Product fields are not in this dataset." in item for item in model.omitted)
    assert any("customer_id" in item for item in model.omitted)
    with_profit = sales_only.assign(profit=[1.0, 2.0], order_id=["A", "A"])
    profit_model = build_overview(with_profit, date(2026, 1, 1), date(2026, 1, 2), "month")
    assert _kpi(profit_model, "Total Profit").value == "$3.00"
    assert _kpi(profit_model, "Profit Margin").value == "25.0%"
    assert _kpi(profit_model, "Total Orders").value == "1"
    assert _kpi(profit_model, "Average Order Value").value == "$12.00"
    assert "Profit by category" not in _titles(profit_model)
    pd.testing.assert_frame_equal(sales_only, before)


def test_cache_keeps_one_result_per_dataset_range_and_period() -> None:
    frame = _frame()
    cache: dict[str, object] = {}
    first = load_overview(cache, "dataset-a", frame, date(2026, 1, 1), date(2026, 2, 1), "month")
    second = load_overview(cache, "dataset-a", frame, date(2026, 1, 1), date(2026, 2, 1), "month")
    daily = load_overview(cache, "dataset-a", frame, date(2026, 1, 1), date(2026, 2, 1), "day")
    other_dataset = load_overview(cache, "dataset-b", frame, date(2026, 1, 1), date(2026, 2, 1), "month")
    narrowed = load_overview(cache, "dataset-a", frame, date(2026, 2, 1), date(2026, 2, 1), "month")
    assert first is second
    assert daily is not first
    assert other_dataset is not first
    assert _kpi(narrowed, "Total Sales").value == "$20.00"
    assert overview_cache_key("dataset-a", date(2026, 1, 1), date(2026, 2, 1), "month") in cache
    assert len(cache) == 4
    pd.testing.assert_frame_equal(frame, _frame())


def test_average_discount_uses_the_existing_discount_overview() -> None:
    frame = _frame()
    frame["discount"] = [0.0, 0.2, 0.2, 0.9]
    before = frame.copy()
    scoped = slice_by_order_date(frame, date(2026, 1, 1), date(2026, 2, 1))
    from src.analytics.discounts import discount_overview

    expected = discount_overview(scoped).average_discount
    model = build_overview(frame, date(2026, 1, 1), date(2026, 2, 1), "month")
    shown = f"{expected:.6f}".rstrip("0").rstrip(".")
    assert _kpi(model, "Average Discount").value == shown
    assert _kpi(model, "Average Discount").note.startswith("Average discount = Unweighted arithmetic mean")
    assert "original recorded scale" in _kpi(model, "Average Discount").note
    assert "not multiplied by 100" in _kpi(model, "Average Discount").note
    pd.testing.assert_frame_equal(frame, before)


def test_average_discount_keeps_fractional_and_whole_number_scales() -> None:
    from src.analytics.discounts import discount_overview

    from dashboard.discount_data import build_discounts

    fractional = pd.DataFrame(
        {
            "order_date": pd.to_datetime(["2026-01-05", "2026-01-06"]),
            "sales": [10.0, 10.0],
            "discount": [0.15, None],
        }
    )
    whole = fractional.copy()
    whole["discount"] = [15, None]
    assert discount_overview(fractional).average_discount == pytest.approx(0.15)
    assert discount_overview(whole).average_discount == pytest.approx(15)
    fraction_overview = build_overview(fractional, date(2026, 1, 5), date(2026, 1, 6), "month")
    whole_overview = build_overview(whole, date(2026, 1, 5), date(2026, 1, 6), "month")
    fraction_discounts = build_discounts(fractional, date(2026, 1, 5), date(2026, 1, 6))
    whole_discounts = build_discounts(whole, date(2026, 1, 5), date(2026, 1, 6))
    def shown(model):
        return next(item for item in model.kpis if item.label == "Average Discount")

    assert _kpi(fraction_overview, "Average Discount").value == "0.15"
    assert _kpi(whole_overview, "Average Discount").value == "15"
    assert shown(fraction_discounts).value == "0.15"
    assert shown(whole_discounts).value == "15"
    for model in (fraction_overview, whole_overview):
        note = _kpi(model, "Average Discount").note
        assert "original recorded scale" in note
        assert "A recorded 0.15 stays 0.15" in note
        assert "a recorded 15 stays 15" in note
    for model in (fraction_discounts, whole_discounts):
        note = shown(model).note
        assert "original recorded scale" in note
        assert "A recorded 0.15 stays 0.15" in note
        assert "a recorded 15 stays 15" in note


@optional_cleaned_sample
def test_overview_page_loads_superstore_and_filters_a_session_dataset() -> None:
    app = AppTest.from_file(str(APP), default_timeout=60)
    app.run()
    assert not app.exception
    assert app.session_state["active_dataset"].row_count == 9994
    assert not any(button.label == "Open Data Upload" for button in app.button)
    assert _visible(app, "Executive Overview")

    frame = _frame()
    stored = frame.copy()
    app.session_state["active_dataset"] = ActiveDataset(
        dataset_id="sample",
        source_name="sample.csv",
        row_count=len(stored),
        column_count=len(stored.columns),
        columns=tuple(stored.columns),
        frame=stored,
        capabilities=detect_capabilities(stored),
    )
    _navigation(app).set_value("Overview").run()
    assert not app.exception
    metrics = {metric.label: str(metric.value) for metric in app.metric}
    assert metrics["Total Sales"] == "$60.00"
    assert metrics["Profit Margin"] == "5.0%"
    assert metrics["Total Order Lines"] == "3"
    assert _visible(app, "Sales and profit by category")
    assert _visible(app, "Sales and profit by region")
    assert _visible(app, "highest category profit")
    assert any("shared_order_dates_order_dates_" in str(key) for key in app.session_state)
    assert any(button.label == "Download overview summary" for button in app.download_button)
    app.date_input[0].set_value((date(2026, 2, 1), date(2026, 2, 1))).run()
    assert not app.exception
    metrics = {metric.label: str(metric.value) for metric in app.metric}
    assert metrics["Total Sales"] == "$20.00"
    pd.testing.assert_frame_equal(app.session_state["active_dataset"].frame, stored)


def _navigation(app: AppTest):
    return next(item for item in app.radio if list(item.options)[:2] == ["Overview", "Sales"])


def _visible(app: AppTest, text: str) -> bool:
    chunks = [str(item.value) for item in list(app.markdown) + list(app.info) + list(app.caption)]
    return any(text in chunk for chunk in chunks)
