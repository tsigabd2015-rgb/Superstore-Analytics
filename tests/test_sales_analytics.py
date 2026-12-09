"""Tests for canonical sales analytics."""

from __future__ import annotations

import pandas as pd
import pytest

from src.analytics.input import AnalyticsDataError
from src.analytics.sales import (
    daily_sales,
    extreme_sales_periods,
    month_over_month_growth,
    monthly_sales,
    quarter_over_quarter_growth,
    quarterly_sales,
    sales_by_calendar_month,
    sales_by_calendar_quarter,
    sales_by_segment,
    sales_overview,
    year_over_year_growth,
    yearly_sales,
)


def _shop() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "order_id": ["A", "A", "B", "C", "C", "D", "E"],
            "order_date": pd.to_datetime(
                ["2024-01-15", "2024-01-20", "2024-02-10", "2024-03-05", "2024-04-02", "2025-01-18", None]
            ),
            "sales": [100.0, 50.0, 0.0, 80.0, 20.0, 200.0, 7.0],
        }
    )


def _indexed(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.set_index("period")


def test_overview_uses_line_sales_and_distinct_orders() -> None:
    frame = _shop()
    before = frame.copy()
    overview = sales_overview(frame)
    assert overview.sales_total == 457
    assert overview.line_count == 7
    assert overview.order_count == 5
    assert overview.average_order_value == pytest.approx(457 / 5)
    assert overview.distinct_date_count == 6
    assert overview.average_daily_sales == pytest.approx(450 / 6)
    assert overview.sales_missing_count == 0
    assert overview.undated_line_count == 1
    assert overview.note is not None
    pd.testing.assert_frame_equal(frame, before)


def test_orders_are_not_double_counted_across_periods() -> None:
    daily = _indexed(daily_sales(_shop()))
    monthly = _indexed(monthly_sales(_shop()))
    quarterly = _indexed(quarterly_sales(_shop()))
    yearly = _indexed(yearly_sales(_shop()))

    assert daily.loc["2024-01-15", "sales"] == 100
    assert daily.loc["2024-01-15", "line_count"] == 1
    assert int(daily.loc["2024-01-15", "order_count"]) == 1
    assert daily.loc["2024-01-20", "sales"] == 50
    assert int(daily.loc["2024-01-20", "order_count"]) == 0

    assert monthly.loc["2024-01", "sales"] == 150
    assert monthly.loc["2024-01", "line_count"] == 2
    assert int(monthly.loc["2024-01", "order_count"]) == 1
    assert monthly.loc["2024-02", "sales"] == 0
    assert monthly.loc["2024-04", "sales"] == 20
    assert int(monthly.loc["2024-04", "order_count"]) == 0
    assert monthly.loc["2025-01", "sales"] == 200
    assert monthly.loc["Undated", "sales"] == 7
    assert int(monthly["order_count"].sum()) == 5

    assert quarterly.loc["2024-Q1", "sales"] == 230
    assert quarterly.loc["2024-Q1", "line_count"] == 4
    assert int(quarterly.loc["2024-Q1", "order_count"]) == 3
    assert quarterly.loc["2024-Q2", "sales"] == 20
    assert int(quarterly.loc["2024-Q2", "order_count"]) == 0
    assert quarterly.loc["2025-Q1", "sales"] == 200
    assert int(quarterly["order_count"].sum()) == 5

    assert yearly.loc["2024", "sales"] == 250
    assert yearly.loc["2024", "line_count"] == 5
    assert int(yearly.loc["2024", "order_count"]) == 3
    assert yearly.loc["2025", "sales"] == 200
    assert int(yearly["order_count"].sum()) == 5


def test_edge_periods_are_incomplete_and_interior_periods_are_complete() -> None:
    monthly = _indexed(monthly_sales(_shop()))
    quarterly = _indexed(quarterly_sales(_shop()))
    yearly = _indexed(yearly_sales(_shop()))
    assert bool(monthly.loc["2024-01", "incomplete"])
    assert not bool(monthly.loc["2024-02", "incomplete"])
    assert not bool(monthly.loc["2024-03", "incomplete"])
    assert not bool(monthly.loc["2024-04", "incomplete"])
    assert bool(monthly.loc["2025-01", "incomplete"])
    assert pd.isna(monthly.loc["Undated", "incomplete"])
    assert bool(quarterly.loc["2024-Q1", "incomplete"])
    assert not bool(quarterly.loc["2024-Q2", "incomplete"])
    assert bool(quarterly.loc["2025-Q1", "incomplete"])
    assert bool(yearly.loc["2024", "incomplete"])
    assert bool(yearly.loc["2025", "incomplete"])
    assert not bool(daily_sales(_shop()).loc[daily_sales(_shop())["period"].eq("2024-01-15"), "incomplete"].item())


def test_growth_uses_the_previous_calendar_period() -> None:
    monthly = _indexed(month_over_month_growth(_shop()))
    quarterly = _indexed(quarter_over_quarter_growth(_shop()))
    yearly = _indexed(year_over_year_growth(_shop()))

    assert monthly.loc["2024-02", "previous_period"] == "2024-01"
    assert monthly.loc["2024-02", "growth"] == pytest.approx(-1)
    assert monthly.loc["2024-04", "previous_period"] == "2024-03"
    assert monthly.loc["2024-04", "growth"] == pytest.approx(-0.75)
    assert monthly.loc["2025-01", "previous_period"] == "2024-12"
    assert pd.isna(monthly.loc["2025-01", "growth"])
    assert "no recorded sales" in monthly.loc["2025-01", "growth_note"]

    assert pd.isna(monthly.loc["2024-03", "growth"])
    assert monthly.loc["2024-03", "previous_sales"] == 0
    assert "zero" in monthly.loc["2024-03", "growth_note"]

    assert quarterly.loc["2024-Q2", "previous_period"] == "2024-Q1"
    assert quarterly.loc["2024-Q2", "growth"] == pytest.approx((20 - 230) / 230)
    assert quarterly.loc["2025-Q1", "previous_period"] == "2024-Q4"
    assert pd.isna(quarterly.loc["2025-Q1", "growth"])

    assert yearly.loc["2025", "previous_period"] == "2024"
    assert yearly.loc["2025", "previous_sales"] == 250
    assert yearly.loc["2025", "growth"] == pytest.approx(-0.2)
    assert pd.isna(yearly.loc["2024", "growth"])
    assert "Undated" not in monthly.index
    assert "Undated" not in yearly.index


def test_calendar_seasonality_pools_years_separately_from_the_monthly_trend() -> None:
    months = sales_by_calendar_month(_shop()).set_index("calendar_month")
    quarters = sales_by_calendar_quarter(_shop()).set_index("calendar_quarter")
    assert list(months.index) == [1, 2, 3, 4]
    assert months.loc[1, "month_name"] == "January"
    assert months.loc[1, "sales"] == 350
    assert months.loc[1, "line_count"] == 3
    assert int(months.loc[1, "order_count"]) == 2
    assert months.loc[1, "year_count"] == 2
    assert months.loc[1, "average_monthly_sales"] == pytest.approx(175)
    assert months.loc[2, "sales"] == 0
    assert months.loc[2, "average_monthly_sales"] == 0
    assert int(months.loc[4, "order_count"]) == 0
    assert quarters.loc[1, "quarter_name"] == "Q1"
    assert quarters.loc[1, "sales"] == 430
    assert quarters.loc[1, "average_quarterly_sales"] == pytest.approx(215)
    assert int(quarters.loc[1, "order_count"]) == 4
    assert quarters.loc[2, "sales"] == 20
    chronological = monthly_sales(_shop())
    assert chronological.loc[chronological["period"].eq("2025-01"), "sales"].item() == 200


def test_extremes_use_chronological_periods_and_keep_explicit_zeros() -> None:
    extremes = extreme_sales_periods(_shop())
    assert extremes.highest_month == "2025-01"
    assert extremes.highest_month_sales == 200
    assert extremes.lowest_month == "2024-02"
    assert extremes.lowest_month_sales == 0
    assert extremes.highest_year == "2024"
    assert extremes.highest_year_sales == 250
    assert extremes.lowest_year == "2025"
    assert extremes.lowest_year_sales == 200
    assert extremes.note is None


def test_extremes_report_a_single_period_and_ties() -> None:
    single = pd.DataFrame(
        {
            "order_id": ["Z"],
            "order_date": pd.to_datetime(["2020-06-15"]),
            "sales": [5.0],
        }
    )
    found = extreme_sales_periods(single)
    assert found.highest_month == "2020-06"
    assert found.lowest_month == "2020-06"
    assert found.highest_year == "2020"
    assert found.lowest_year == "2020"
    assert found.note is not None
    assert "Only one month" in found.note
    assert "Only one year" in found.note
    tied = pd.DataFrame(
        {
            "order_id": ["A", "B"],
            "order_date": pd.to_datetime(["2026-01-01", "2026-03-04"]),
            "sales": [10.0, 10.0],
        }
    )
    tie = extreme_sales_periods(tied)
    assert tie.highest_month == "2026-01"
    assert tie.lowest_month == "2026-01"
    assert tie.note is not None
    assert "2 months share the highest" in tie.note
    assert "2 months share the lowest" in tie.note


def test_missing_order_id_leaves_order_metrics_empty() -> None:
    frame = pd.DataFrame(
        {
            "order_date": pd.to_datetime(["2026-05-01", "2026-05-01", "2026-06-02"]),
            "sales": [4.0, 6.0, 5.0],
        }
    )
    overview = sales_overview(frame)
    assert overview.sales_total == 15
    assert overview.line_count == 3
    assert overview.order_count is None
    assert overview.average_order_value is None
    assert overview.distinct_date_count == 2
    assert overview.average_daily_sales == pytest.approx(7.5)
    assert overview.note is not None
    assert "order_id" in overview.note
    assert monthly_sales(frame)["order_count"].isna().all()


def test_missing_dates_and_sales_remain_in_the_line_count() -> None:
    undated = pd.DataFrame(
        {
            "order_date": pd.to_datetime([None, None]),
            "sales": [3.0, 4.0],
        }
    )
    overview = sales_overview(undated)
    assert overview.sales_total == 7
    assert overview.line_count == 2
    assert overview.distinct_date_count == 0
    assert overview.average_daily_sales is None
    assert overview.undated_line_count == 2
    assert month_over_month_growth(undated).empty
    assert extreme_sales_periods(undated).highest_month is None
    assert sales_by_calendar_month(undated).empty
    assert sales_by_calendar_quarter(undated).empty

    partial = pd.DataFrame(
        {
            "order_id": ["A", "A"],
            "order_date": pd.to_datetime(["2026-01-02", "2026-01-02"]),
            "sales": [10.0, None],
        }
    )
    before = partial.copy()
    found = sales_overview(partial)
    assert found.line_count == 2
    assert found.sales_total == 10
    assert found.sales_missing_count == 1
    assert found.order_count == 1
    assert found.average_order_value == 10
    assert found.average_daily_sales == 10
    pd.testing.assert_frame_equal(partial, before)


def test_sales_requires_canonical_datetime_and_numeric_columns() -> None:
    with pytest.raises(AnalyticsDataError) as missing:
        sales_overview(pd.DataFrame({"sales": [1.0]}))
    assert missing.value.code == "missing_field"
    with pytest.raises(AnalyticsDataError) as kaggle:
        monthly_sales(pd.DataFrame({"Order Date": pd.to_datetime(["2026-01-01"]), "Sales": [8.0]}))
    assert kaggle.value.code == "missing_field"
    with pytest.raises(AnalyticsDataError) as unparsed:
        yearly_sales(pd.DataFrame({"order_date": ["2026-01-01"], "sales": [8.0]}))
    assert unparsed.value.code == "invalid_type"


def test_empty_dated_frame_has_no_calendar_pattern() -> None:
    empty = pd.DataFrame(
        {
            "order_date": pd.to_datetime(pd.Series([], dtype="datetime64[ns]")),
            "sales": pd.Series([], dtype="float"),
        }
    )
    assert sales_by_calendar_month(empty).empty
    assert sales_by_calendar_quarter(empty).empty
    assert monthly_sales(empty).empty
    assert extreme_sales_periods(empty).highest_month is None


def test_each_call_leaves_the_input_unchanged() -> None:
    frame = _shop()
    before = frame.copy()
    sales_overview(frame)
    daily_sales(frame)
    monthly_sales(frame)
    quarterly_sales(frame)
    yearly_sales(frame)
    month_over_month_growth(frame)
    quarter_over_quarter_growth(frame)
    year_over_year_growth(frame)
    sales_by_calendar_month(frame)
    sales_by_calendar_quarter(frame)
    extreme_sales_periods(frame)
    sales_by_segment(frame.assign(segment="Consumer"))
    pd.testing.assert_frame_equal(frame, before)


def test_segment_sales_keep_line_sales_and_omit_a_zero_sales_margin() -> None:
    frame = pd.DataFrame(
        {
            "order_id": ["A", "A", "B", "C"],
            "order_date": pd.to_datetime(["2026-01-01", "2026-01-02", "2026-01-03", "2026-01-04"]),
            "segment": ["Consumer", "Corporate", "Hold", None],
            "sales": [10.0, 30.0, 0.0, 100.0],
            "profit": [4.0, 3.0, 5.0, 1.0],
        }
    )
    result = sales_by_segment(frame)
    table = result.table.set_index("segment")
    assert list(result.table["segment"]) == ["Corporate", "Consumer", "Hold"]
    assert table.loc["Consumer", "sales"] == 10.0
    assert table.loc["Corporate", "sales"] == 30.0
    assert table.loc["Consumer", "order_count"] == 1
    assert table.loc["Corporate", "order_count"] == 1
    assert table.loc["Corporate", "average_order_value"] == 30.0
    assert table.loc["Consumer", "average_order_value"] == 10.0
    assert pd.isna(table.loc["Hold", "profit_margin"])
    assert table.loc["Hold", "average_order_value"] == 0.0
    assert table.loc["Corporate", "profit_margin"] == pytest.approx(0.1)
    assert table.loc["Corporate", "sales_share"] == pytest.approx(30 / 140)
    assert result.excluded_line_count == 1
    assert "not RFM labels" in (result.note or "")


def test_segment_sales_require_segment_and_skip_orders_when_absent() -> None:
    with pytest.raises(AnalyticsDataError, match="segment and sales"):
        sales_by_segment(pd.DataFrame({"sales": [1.0]}))
    result = sales_by_segment(pd.DataFrame({"segment": ["Consumer"], "sales": [8.0]}))
    assert "order_count" not in result.table.columns
    assert "average_order_value" not in result.table.columns
    assert "profit_margin" not in result.table.columns
    assert result.table.loc[0, "sales_share"] == 1.0
