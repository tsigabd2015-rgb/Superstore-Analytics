"""Tests for canonical analytics capabilities and shared totals."""

from __future__ import annotations

import pandas as pd
import pytest

from src.analytics.aggregates import (
    aggregate_by_order_date,
    aggregate_orders,
    profit_margin,
    summarise_lines,
)
from src.analytics.capabilities import available_capability_names, detect_capabilities
from src.analytics.input import AnalyticsDataError, validate_analytics_frame


def _lines() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "order_id": ["A", "A", "B"],
            "order_date": pd.to_datetime(["2026-01-15", "2026-01-15", "2026-02-02"]),
            "customer_id": ["C1", "C1", "C2"],
            "category": ["Grocery", "Grocery", "Electronics"],
            "sales": [100.0, 10.0, 40.0],
            "profit": [50.0, 0.0, 10.0],
        }
    )


def test_capability_detection_follows_available_columns() -> None:
    sales_only = pd.DataFrame({"order_date": pd.to_datetime(["2026-01-01"]), "sales": [5.0]})
    names = available_capability_names(sales_only)
    assert names == ("sales",)
    product = sales_only.assign(product_name=["Tea"])
    regional = sales_only.assign(city=["Austin"])
    customer = sales_only.assign(customer_id=["C1"])
    discount = sales_only.assign(discount=[0.1])
    shipping = sales_only.assign(ship_mode=["Ground"])
    profit = sales_only.assign(profit=[1.0])
    assert "product" in available_capability_names(product)
    assert "product" in available_capability_names(sales_only.assign(product_id=["P1"]))
    assert "regional" in available_capability_names(regional)
    assert "customer" in available_capability_names(customer)
    assert "discount" in available_capability_names(discount)
    assert "shipping" in available_capability_names(shipping)
    assert "profitability" in available_capability_names(profit)


def test_profitability_does_not_use_cost_and_kaggle_names_do_not_qualify() -> None:
    cost_only = pd.DataFrame(
        {"order_date": pd.to_datetime(["2026-01-01"]), "sales": [5.0], "cost": [2.0]}
    )
    profitability = next(item for item in detect_capabilities(cost_only) if item.name == "profitability")
    assert not profitability.available
    assert "not used to calculate profit" in profitability.reason
    kaggle = pd.DataFrame({"Order Date": ["2026-01-01"], "Sales": [5.0], "Profit": [1.0]})
    assert available_capability_names(kaggle) == ()


def test_regional_capability_accepts_any_geographic_field() -> None:
    sales = pd.DataFrame({"sales": [5.0]})
    assert "regional" not in available_capability_names(sales)
    for column in ("country", "region", "state", "city"):
        frame = sales.assign(**{column: ["North"]})
        found = {item.name: item for item in detect_capabilities(frame)}
        assert found["regional"].available
        assert column in found["regional"].present_fields
        assert found["sales"].available is False
        assert found["product"].available is False
        assert found["customer"].available is False
        assert found["discount"].available is False
        assert found["shipping"].available is False
        assert found["profitability"].available is False


def test_optional_fields_control_each_capability() -> None:
    frame = pd.DataFrame({"sales": [8.0], "region": ["West"]})
    found = {item.name: item for item in detect_capabilities(frame)}
    assert found["regional"].available
    assert not found["sales"].available
    assert "order_date" in found["sales"].missing_fields
    assert not found["customer"].available
    assert not found["shipping"].available
    assert not found["discount"].available


def test_sales_profit_and_margin_use_totals() -> None:
    frame = _lines()
    before = frame.copy()
    totals = summarise_lines(frame)
    assert totals.line_count == 3
    assert totals.sales_total == 150
    assert totals.profit_total == 60
    assert totals.profit_margin == pytest.approx(60 / 150)
    line_mean = ((50 / 100) + (0 / 10) + (10 / 40)) / 3
    assert totals.profit_margin != pytest.approx(line_mean)
    assert profit_margin(60, 150)[0] == pytest.approx(60 / 150)
    pd.testing.assert_frame_equal(frame, before)


def test_one_order_with_several_lines_is_counted_once() -> None:
    frame = _lines()
    totals = summarise_lines(frame)
    assert totals.order_count == 2
    assert totals.customer_count == 2
    assert totals.average_order_value == pytest.approx(150 / 2)
    orders = aggregate_orders(frame).set_index("order_id")
    assert len(orders) == 2
    assert orders.loc["A", "line_count"] == 2
    assert orders.loc["A", "sales"] == 110
    assert orders.loc["B", "sales"] == 40
    assert orders.loc["A", "customer_id"] == "C1"


def test_order_metrics_require_order_id() -> None:
    frame = pd.DataFrame(
        {"order_date": pd.to_datetime(["2026-01-01", "2026-01-02"]), "sales": [4.0, 6.0]}
    )
    totals = summarise_lines(frame)
    assert totals.order_count is None
    assert totals.customer_count is None
    assert totals.average_order_value is None
    assert totals.sales_total == 10
    with pytest.raises(AnalyticsDataError) as caught:
        aggregate_orders(frame)
    assert caught.value.code == "missing_field"


def test_missing_optional_profit_is_not_invented() -> None:
    frame = pd.DataFrame(
        {
            "order_id": ["A"],
            "order_date": pd.to_datetime(["2026-03-01"]),
            "sales": [12.0],
        }
    )
    totals = summarise_lines(frame)
    assert totals.profit_total is None
    assert totals.profit_margin is None
    assert totals.margin_note == "Aggregate margin needs both profit and sales."
    assert "profit" not in aggregate_orders(frame).columns


def test_zero_sales_leave_margin_undefined() -> None:
    frame = pd.DataFrame(
        {
            "order_date": pd.to_datetime(["2026-01-01", "2026-01-02"]),
            "sales": [0.0, 0.0],
            "profit": [3.0, -3.0],
        }
    )
    totals = summarise_lines(frame)
    assert totals.line_count == 2
    assert totals.sales_total == 0
    assert totals.profit_total == 0
    assert totals.profit_margin is None
    assert totals.margin_note is not None
    assert "zero" in totals.margin_note


def test_missing_measure_values_are_counted_and_rows_remain() -> None:
    frame = pd.DataFrame(
        {
            "order_id": ["A", "A", None],
            "order_date": pd.to_datetime(["2026-01-01", "2026-01-01", "2026-01-03"]),
            "sales": [5.0, None, 7.0],
            "customer_id": ["C1", "C1", None],
        }
    )
    before = frame.copy()
    totals = summarise_lines(frame)
    assert totals.line_count == 3
    assert totals.sales_total == 12
    assert totals.sales_missing_count == 1
    assert totals.order_count == 1
    assert totals.customer_count == 1
    assert totals.average_order_value == pytest.approx(5)
    pd.testing.assert_frame_equal(frame, before)


def test_date_aggregation_counts_an_order_in_one_period() -> None:
    frame = pd.DataFrame(
        {
            "order_id": ["A", "A", "B"],
            "order_date": pd.to_datetime(["2026-01-15", "2026-02-02", None]),
            "sales": [10.0, 5.0, 4.0],
        }
    )
    monthly = aggregate_by_order_date(frame, period="month").set_index("period")
    assert monthly.loc["2026-01", "sales"] == 10
    assert monthly.loc["2026-01", "order_count"] == 1
    assert monthly.loc["2026-02", "sales"] == 5
    assert monthly.loc["2026-02", "order_count"] == 0
    assert monthly.loc["Undated", "line_count"] == 1
    assert monthly.loc["Undated", "sales"] == 4
    assert int(monthly["order_count"].sum()) == 2
    assert int(monthly["line_count"].sum()) == 3


def test_validate_rejects_unparsed_measures_without_changing_the_table() -> None:
    frame = pd.DataFrame({"order_date": ["2026-01-01"], "sales": ["10"]})
    before = frame.copy()
    with pytest.raises(AnalyticsDataError) as caught:
        validate_analytics_frame(frame)
    assert caught.value.code == "invalid_type"
    pd.testing.assert_frame_equal(frame, before)


def test_all_missing_sales_are_not_reported_as_zero() -> None:
    frame = pd.DataFrame(
        {
            "order_date": pd.to_datetime(["2026-01-01", "2026-01-02"]),
            "sales": pd.Series([pd.NA, pd.NA], dtype="Float64"),
        }
    )
    totals = summarise_lines(frame)
    assert totals.line_count == 2
    assert totals.sales_total is None
    assert totals.sales_missing_count == 2
