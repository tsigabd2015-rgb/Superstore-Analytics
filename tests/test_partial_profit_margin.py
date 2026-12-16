"""Profit margin uses only lines with both recorded profit and recorded sales."""

from __future__ import annotations

from tests.optional_sample import optional_cleaned_sample
import io
from datetime import date

import pandas as pd
import pytest

from dashboard.canonical_loader import default_cleaned_path, load_canonical_dataset
from dashboard.customer_data import build_customers
from dashboard.discount_data import build_discounts
from dashboard.overview_data import build_overview
from dashboard.product_data import build_products
from dashboard.region_data import build_regions
from src.analytics.aggregates import missing_profit_notice, summarise_lines
from src.analytics.customers import customer_performance
from src.analytics.products import product_performance
from src.analytics.regions import regional_performance


def test_complete_profit_keeps_the_original_margin() -> None:
    frame = _frame([10.0, 30.0], [2.0, 6.0])
    totals = summarise_lines(frame)
    assert totals.sales_total == 40
    assert totals.profit_total == 8
    assert totals.profit_missing_count == 0
    assert totals.profit_margin == pytest.approx(8 / 40)
    assert missing_profit_notice(totals.profit_missing_count) is None
    assert float(product_performance(frame).table["profit_margin"].iloc[0]) == pytest.approx(8 / 40)


def test_one_missing_profit_leaves_that_lines_sales_out_of_the_margin() -> None:
    frame = _frame([10.0, 30.0], [4.0, None])
    totals = summarise_lines(frame)
    assert totals.sales_total == 40
    assert totals.profit_total == 4
    assert totals.profit_missing_count == 1
    assert totals.profit_recorded_count == 1
    assert totals.profit_missing_share == pytest.approx(0.5)
    assert totals.profit_margin == pytest.approx(4 / 10)
    assert totals.profit_margin != pytest.approx(4 / 40)
    _assert_dashboard(frame, sales=40, profit=4, margin=4 / 10, missing=1)


def test_several_missing_profit_values_stay_out_of_both_sides() -> None:
    frame = _frame([10.0, 20.0, 30.0], [5.0, None, None])
    totals = summarise_lines(frame)
    assert totals.sales_total == 60
    assert totals.profit_total == 5
    assert totals.profit_missing_count == 2
    assert totals.profit_recorded_count == 1
    assert totals.profit_missing_share == pytest.approx(2 / 3)
    assert totals.profit_margin == pytest.approx(5 / 10)
    assert "2 order lines have no recorded profit" in (missing_profit_notice(2) or "")


def test_all_missing_profit_makes_margin_unavailable() -> None:
    frame = _frame([10.0, 15.0], [None, None])
    totals = summarise_lines(frame)
    assert totals.sales_total == 25
    assert totals.profit_total is None
    assert totals.profit_missing_count == 2
    assert totals.profit_recorded_count == 0
    assert totals.profit_missing_share == 1
    assert totals.profit_margin is None
    assert "needs both" in (totals.margin_note or "")
    overview = build_overview(frame, date(2026, 1, 1), date(2026, 1, 31), "month")
    regions = build_regions(frame, date(2026, 1, 1), date(2026, 1, 31), level="region")
    discounts = build_discounts(frame.assign(discount=0.0), date(2026, 1, 1), date(2026, 1, 31))
    assert _kpi(overview, "Total Sales").value == "$25.00"
    assert _kpi(overview, "Profit Margin").value == "Unavailable"
    assert "needs both" in (_kpi(overview, "Profit Margin").note or "")
    assert _kpi(overview, "Order Lines with Missing Profit").value == "2"
    assert _kpi(regions, "Overall Profit Margin").value == "Unavailable"
    assert "needs both" in (_kpi(regions, "Overall Profit Margin").note or "")
    assert _kpi(discounts, "Overall Profit Margin").value == "Unavailable"
    assert "needs both" in (_kpi(discounts, "Overall Profit Margin").note or "")


def test_zero_sales_with_recorded_profit_leave_margin_undefined() -> None:
    frame = _frame([0.0, 0.0], [3.0, -3.0])
    totals = summarise_lines(frame)
    assert totals.sales_total == 0
    assert totals.profit_total == 0
    assert totals.profit_missing_count == 0
    assert totals.profit_margin is None
    assert "zero" in (totals.margin_note or "")


def test_missing_sales_and_missing_profit_use_only_complete_lines() -> None:
    frame = _frame([10.0, None, 8.0], [5.0, 2.0, None])
    totals = summarise_lines(frame)
    assert totals.sales_total == 18
    assert totals.profit_total == 7
    assert totals.profit_missing_count == 1
    assert totals.profit_margin == pytest.approx(5 / 10)


def test_negative_profit_with_a_missing_value_is_not_treated_as_zero() -> None:
    frame = _frame([10.0, 30.0], [-4.0, None])
    totals = summarise_lines(frame)
    assert totals.profit_total == -4
    assert totals.profit_missing_count == 1
    assert totals.profit_margin == pytest.approx(-4 / 10)
    regions = regional_performance(frame).table
    assert float(regions.loc[regions["region"].eq("West"), "profit"].iloc[0]) == -4
    assert float(regions.loc[regions["region"].eq("West"), "profit_margin"].iloc[0]) == pytest.approx(-4 / 10)
    assert pd.isna(regions.loc[regions["region"].eq("East"), "profit_margin"].iloc[0])
    customers = customer_performance(frame).table.set_index("customer_id")
    assert float(customers.loc["C0", "profit_margin"]) == pytest.approx(-4 / 10)
    assert pd.isna(customers.loc["C1", "profit_margin"])


def test_zero_recorded_profit_is_not_counted_as_missing() -> None:
    frame = _frame([10.0, 10.0], [0.0, 4.0])
    totals = summarise_lines(frame)
    assert totals.profit_missing_count == 0
    assert totals.profit_total == 4
    assert totals.profit_margin == pytest.approx(4 / 20)


def test_nonfinite_profit_is_coverage_not_zero() -> None:
    frame = _frame([10.0, 10.0, 10.0], [4.0, float("inf"), 0.0])
    totals = summarise_lines(frame)
    assert totals.sales_total == 30
    assert totals.profit_total == 4
    assert totals.profit_recorded_count == 2
    assert totals.profit_missing_count == 1
    assert totals.profit_missing_share == pytest.approx(1 / 3)
    assert totals.profit_margin == pytest.approx(4 / 20)
    overview = build_overview(frame, date(2026, 1, 1), date(2026, 1, 31), "month")
    assert _kpi(overview, "Order Lines with Recorded Profit").value == "2"
    assert _kpi(overview, "Missing Profit Coverage").value == "33.3%"
    exported = pd.read_csv(io.StringIO(build_products(frame, date(2026, 1, 1), date(2026, 1, 31)).product_csv or ""))
    assert exported["profit"].sum() == 4


@optional_cleaned_sample
def test_sample_superstore_has_no_missing_profit() -> None:
    frame = load_canonical_dataset(default_cleaned_path()).frame
    totals = summarise_lines(frame)
    assert totals.line_count == 9994
    assert totals.order_count == 5009
    assert totals.profit_missing_count == 0
    assert totals.profit_recorded_count == totals.line_count
    assert totals.profit_missing_share == 0
    assert totals.sales_total == pytest.approx(2297200.86, abs=0.01)
    assert totals.profit_total == pytest.approx(286397.02, abs=0.01)
    assert totals.profit_margin == pytest.approx(totals.profit_total / totals.sales_total)
    overview = build_overview(frame, date(2014, 1, 3), date(2017, 12, 30), "month")
    assert _kpi(overview, "Total Sales").value == "$2,297,200.86"
    assert _kpi(overview, "Total Profit").value == "$286,397.02"
    assert _kpi(overview, "Profit Margin").value == "12.5%"
    assert all("no recorded profit" not in note for note in overview.notes)
    assert all(item.label != "Order Lines with Missing Profit" for item in overview.secondary)


def _assert_dashboard(frame: pd.DataFrame, *, sales: float, profit: float, margin: float, missing: int) -> None:
    overview = build_overview(frame, date(2026, 1, 1), date(2026, 1, 31), "month")
    products = build_products(frame, date(2026, 1, 1), date(2026, 1, 31))
    regions = build_regions(frame, date(2026, 1, 1), date(2026, 1, 31), level="region")
    customers = build_customers(frame, date(2026, 1, 1), date(2026, 1, 31))
    assert _kpi(overview, "Total Sales").value == f"${sales:,.2f}"
    assert _kpi(overview, "Total Profit").value == f"${profit:,.2f}"
    assert _kpi(overview, "Profit Margin").value == f"{margin:.1%}"
    assert _kpi(overview, "Order Lines with Missing Profit").value == str(missing)
    assert _kpi(overview, "Order Lines with Recorded Profit").value == str(len(frame) - missing)
    assert _kpi(overview, "Missing Profit Coverage").value == f"{missing / len(frame):.1%}"
    assert any("not treated as zero" in note for note in overview.notes)
    assert any("not treated as zero" in note for note in products.notes)
    assert any("not treated as zero" in note for note in regions.notes)
    assert any("not treated as zero" in note for note in customers.notes)
    exported = pd.read_csv(io.StringIO(products.product_csv or ""))
    assert exported["sales"].sum() == sales
    assert exported["profit"].sum() == profit
    assert "profit_margin" in exported.columns
    assert exported["profit_margin"].isna().any()


def _frame(sales: list[object], profit: list[object]) -> pd.DataFrame:
    count = len(sales)
    return pd.DataFrame(
        {
            "order_id": [f"O{index}" for index in range(count)],
            "order_date": pd.to_datetime(["2026-01-05"] * count),
            "customer_id": [f"C{index}" for index in range(count)],
            "region": ["West" if index == 0 else "East" for index in range(count)],
            "product_name": [f"P{index}" for index in range(count)],
            "sales": pd.to_numeric(pd.Series(sales), errors="coerce"),
            "profit": pd.to_numeric(pd.Series(profit), errors="coerce"),
        }
    )


def _kpi(model, label: str):
    return next(item for item in (*model.kpis, *getattr(model, "secondary", ())) if item.label == label)
