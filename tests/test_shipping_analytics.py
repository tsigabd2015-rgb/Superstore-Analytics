"""Tests for canonical shipping analytics."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path

import pandas as pd
import pytest

from src.analytics.aggregates import format_currency
from src.analytics.capabilities import available_capability_names
from src.analytics.input import AnalyticsDataError
from src.analytics.shipping import (
    DEFAULT_DURATION_THRESHOLDS,
    shipping_by_customer_segment,
    shipping_by_region,
    shipping_delay_analysis,
    shipping_duration_distribution,
    shipping_mode_performance,
    shipping_overview,
)
from tests.optional_sample import optional_raw_sample


def _shop() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "order_id": ["O1", "O1", "O2", "O3", "O4", "O5", "O6", "O6", "O7", "O7", None],
            "order_date": pd.to_datetime(
                [
                    "2026-01-01",
                    "2026-01-01",
                    "2026-01-01",
                    "2026-01-10",
                    "2026-01-05",
                    None,
                    "2026-01-02",
                    "2026-01-02",
                    "2026-01-03",
                    "2026-01-03",
                    "2026-01-01",
                ]
            ),
            "ship_date": pd.to_datetime(
                [
                    "2026-01-01",
                    "2026-01-01",
                    "2026-01-04",
                    "2026-01-08",
                    None,
                    "2026-01-06",
                    "2026-01-03",
                    "2026-01-06",
                    "2026-01-03",
                    "2026-01-03",
                    "2026-01-02",
                ]
            ),
            "ship_mode": [
                "Standard",
                "Standard",
                "Second",
                "Standard",
                "Standard",
                "Second",
                "Standard",
                "Standard",
                "Standard",
                "Second",
                "Standard",
            ],
            "sales": [50.0, 10.0, 30.0, 20.0, 8.0, 4.0, 6.0, 7.0, 9.0, 11.0, 5.0],
            "profit": [10.0, -2.0, 5.0, -15.0, 2.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            "region": ["West", "West", "East", "West", "East", "West", "East", "East", "West", "West", None],
            "segment": [
                "Consumer",
                "Consumer",
                "Corporate",
                "Consumer",
                "Home",
                "Consumer",
                "Corporate",
                "Corporate",
                "Consumer",
                "Consumer",
                None,
            ],
        }
    )


def test_overview_separates_lines_orders_and_duration_status() -> None:
    frame = _shop()
    before = frame.copy()
    overview = shipping_overview(frame)
    assert overview.line_count == 11
    assert overview.order_count == 7
    assert overview.unidentified_line_count == 1
    assert overview.valid_order_count == 3
    assert overview.valid_line_count == 8
    assert overview.missing_ship_date_order_count == 1
    assert overview.missing_ship_date_line_count == 1
    assert overview.invalid_ship_date_order_count == 1
    assert overview.invalid_ship_date_line_count == 1
    assert overview.missing_order_date_order_count == 1
    assert overview.inconsistent_order_count == 1
    assert overview.average_order_duration_days == pytest.approx(1)
    assert overview.median_order_duration_days == pytest.approx(0)
    assert overview.minimum_order_duration_days == 0
    assert overview.maximum_order_duration_days == 3
    line_mean = (0 + 0 + 3 + 1 + 4 + 0 + 0 + 1) / 8
    assert overview.average_order_duration_days != pytest.approx(line_mean)
    assert overview.same_day_order_share == pytest.approx(2 / 3)
    assert overview.same_day_line_share == pytest.approx(0.5)
    assert list(overview.thresholds["threshold_days"]) == list(DEFAULT_DURATION_THRESHOLDS)
    assert list(overview.thresholds["order_count"]) == [2, 2, 3]
    assert overview.inconsistent_orders.loc[0, "order_id"] == "O6"
    assert "ship dates differ across lines" in overview.inconsistent_orders.loc[0, "reason"]
    assert overview.note is not None
    assert "not a delivery time" in overview.note
    assert "not treated as zero" in overview.note
    assert "do not show that a shipping mode caused" in overview.note
    pd.testing.assert_frame_equal(frame, before)


def test_same_day_multiday_and_calendar_day_boundaries() -> None:
    distribution = shipping_duration_distribution(_shop()).table.set_index("duration_days")
    assert list(distribution.index) == [0, 3]
    assert distribution.loc[0, "order_count"] == 2
    assert distribution.loc[0, "line_count"] == 4
    assert distribution.loc[0, "sales"] == 80
    assert distribution.loc[0, "profit"] == 10
    assert distribution.loc[3, "order_count"] == 1
    assert distribution.loc[3, "sales"] == 30
    assert -2 not in distribution.index

    timed = pd.DataFrame(
        {
            "order_id": ["A", "B"],
            "order_date": pd.to_datetime(["2026-01-01 23:00", "2026-01-01 01:00"]),
            "ship_date": pd.to_datetime(["2026-01-02 01:00", "2026-01-01 23:00"]),
            "ship_mode": ["Ground", "Ground"],
        }
    )
    durations = shipping_duration_distribution(timed).table.set_index("duration_days")
    assert durations.loc[0, "order_count"] == 1
    assert durations.loc[1, "order_count"] == 1


def test_delay_threshold_is_inclusive_and_configurable() -> None:
    delay = shipping_delay_analysis(_shop(), threshold_days=2)
    groups = delay.table.set_index("group")
    assert list(delay.table["group"]) == ["within_threshold", "above_threshold"]
    assert "late" not in " ".join(delay.table["group"])
    assert groups.loc["within_threshold", "order_count"] == 2
    assert groups.loc["within_threshold", "line_count"] == 4
    assert groups.loc["within_threshold", "sales"] == 80
    assert groups.loc["within_threshold", "profit"] == 10
    assert groups.loc["within_threshold", "average_order_duration_days"] == pytest.approx(0)
    assert groups.loc["within_threshold", "profit_margin"] == pytest.approx(10 / 80)
    assert groups.loc["above_threshold", "order_count"] == 1
    assert groups.loc["above_threshold", "sales"] == 30
    assert groups.loc["above_threshold", "average_order_duration_days"] == pytest.approx(3)
    assert delay.above_threshold_order_share == pytest.approx(1 / 3)
    assert delay.excluded_order_count == 4
    assert delay.excluded_sales == 45
    assert delay.unidentified_sales == 5
    assert delay.note is not None
    assert "was late" in delay.note

    boundary = pd.DataFrame(
        {
            "order_id": ["A", "B"],
            "order_date": pd.to_datetime(["2026-01-01", "2026-01-01"]),
            "ship_date": pd.to_datetime(["2026-01-03", "2026-01-04"]),
            "sales": [10.0, 10.0],
            "profit": [1.0, -4.0],
        }
    )
    exact = shipping_delay_analysis(boundary, threshold_days=2).table.set_index("group")
    assert exact.loc["within_threshold", "order_count"] == 1
    assert exact.loc["above_threshold", "order_count"] == 1
    assert exact.loc["above_threshold", "profit"] == -4
    wider = shipping_overview(boundary, thresholds=(5, 0))
    assert list(wider.thresholds["threshold_days"]) == [0, 5]
    assert list(wider.thresholds["order_count"]) == [0, 2]
    with pytest.raises(AnalyticsDataError) as rejected:
        shipping_delay_analysis(boundary, threshold_days=-1)
    assert rejected.value.code == "invalid_input"


def test_mode_region_and_segment_do_not_collapse_conflicts() -> None:
    modes = shipping_mode_performance(_shop())
    by_mode = modes.table.set_index("ship_mode")
    assert modes.split_order_count == 1
    assert by_mode.loc["Standard", "line_count"] == 8
    assert by_mode.loc["Standard", "order_count"] == 4
    assert by_mode.loc["Standard", "sales"] == 115
    assert by_mode.loc["Standard", "profit"] == -1
    assert by_mode.loc["Standard", "profit_margin"] == pytest.approx(-1 / 115)
    assert by_mode.loc["Standard", "average_order_duration_days"] == pytest.approx(0)
    assert by_mode.loc["Standard", "missing_ship_date_order_count"] == 1
    assert by_mode.loc["Standard", "invalid_ship_date_order_count"] == 1
    assert by_mode.loc["Standard", "inconsistent_date_order_count"] == 1
    assert by_mode.loc["Second", "line_count"] == 3
    assert by_mode.loc["Second", "order_count"] == 2
    assert by_mode.loc["Second", "sales"] == 45
    assert by_mode.loc["Second", "average_order_duration_days"] == pytest.approx(3)
    assert by_mode.loc["Second", "missing_order_date_order_count"] == 1
    assert "not placed in one group" in (modes.note or "")

    regions = shipping_by_region(_shop())
    by_region = regions.table.set_index("region")
    assert by_region.loc["West", "sales"] == 104
    assert by_region.loc["West", "profit"] == -4
    assert by_region.loc["West", "average_order_duration_days"] == pytest.approx(0)
    assert by_region.loc["East", "sales"] == 51
    assert by_region.loc["East", "average_order_duration_days"] == pytest.approx(3)
    assert by_region.loc["East", "inconsistent_date_order_count"] == 1
    assert regions.unlabeled_sales == 5

    segments = shipping_by_customer_segment(_shop()).table.set_index("segment")
    assert segments.loc["Consumer", "sales"] == 104
    assert segments.loc["Corporate", "sales"] == 43
    assert segments.loc["Corporate", "order_count"] == 2
    assert segments.loc["Home", "missing_ship_date_order_count"] == 1
    assert "Home" in segments.index


def test_duplicate_lines_and_inconsistent_dates_do_not_choose_a_date() -> None:
    duplicate = pd.DataFrame(
        {
            "order_id": ["O1", "O1"],
            "order_date": pd.to_datetime(["2026-01-01", "2026-01-01"]),
            "ship_date": pd.to_datetime(["2026-01-03", "2026-01-03"]),
            "ship_mode": ["Ground", "Ground"],
            "sales": [10.0, 10.0],
            "profit": [2.0, 2.0],
        }
    )
    overview = shipping_overview(duplicate)
    assert overview.order_count == 1
    assert overview.line_count == 2
    assert overview.average_order_duration_days == pytest.approx(2)
    distributed = shipping_duration_distribution(duplicate).table
    assert distributed.loc[0, "order_count"] == 1
    assert distributed.loc[0, "line_count"] == 2
    assert distributed.loc[0, "sales"] == 20

    disagreed = pd.DataFrame(
        {
            "order_id": ["O1", "O1", "O2", "O2"],
            "order_date": pd.to_datetime(["2026-01-01", "2026-01-02", "2026-01-01", "2026-01-01"]),
            "ship_date": pd.to_datetime(["2026-01-03", "2026-01-03", "2026-01-04", None]),
            "ship_mode": ["Ground", "Air", "Ground", "Ground"],
            "sales": [5.0, 6.0, 7.0, 8.0],
        }
    )
    result = shipping_overview(disagreed)
    reasons = result.inconsistent_orders.set_index("order_id")["reason"]
    assert "order dates differ across lines" in reasons["O1"]
    assert "some lines have no ship date" in reasons["O2"]
    assert result.valid_order_count == 0
    assert result.average_order_duration_days is None
    assert shipping_duration_distribution(disagreed).table.empty
    modes = shipping_mode_performance(disagreed)
    assert modes.split_order_count == 1
    assert modes.table.set_index("ship_mode").loc["Ground", "order_count"] == 1
    assert modes.table.set_index("ship_mode").loc["Air", "order_count"] == 0
    assert modes.table.set_index("ship_mode").loc["Ground", "sales"] == 5 + 7 + 8


def test_optional_fields_zero_sales_and_capability_rule() -> None:
    modes_only = pd.DataFrame(
        {
            "order_id": ["O1"],
            "order_date": pd.to_datetime(["2026-01-01"]),
            "ship_mode": ["Ground"],
            "sales": [12.0],
        }
    )
    overview = shipping_overview(modes_only)
    assert overview.average_order_duration_days is None
    assert overview.missing_ship_date_order_count == 1
    assert "ship_date is absent" in (overview.note or "")
    assert "profit" not in shipping_mode_performance(modes_only).table.columns
    assert shipping_duration_distribution(modes_only).table.empty
    assert shipping_delay_analysis(modes_only).table.empty
    assert shipping_by_region(modes_only).table.empty
    assert "No region labels" in (shipping_by_region(modes_only).note or "")
    assert shipping_by_customer_segment(modes_only).table.empty

    zeros = pd.DataFrame(
        {
            "order_id": ["O1", "O2"],
            "order_date": pd.to_datetime(["2026-01-01", "2026-01-01"]),
            "ship_date": pd.to_datetime(["2026-01-01", "2026-01-02"]),
            "sales": [0.0, 0.0],
            "profit": [4.0, -4.0],
            "ship_mode": ["Ground", "Ground"],
        }
    )
    zero_overview = shipping_overview(zeros)
    assert zero_overview.average_order_duration_days == pytest.approx(0.5)
    assert pd.isna(shipping_mode_performance(zeros).table.loc[0, "profit_margin"])
    assert "total sales are zero" in (zero_overview.note or "")

    with pytest.raises(AnalyticsDataError) as missing:
        shipping_overview(pd.DataFrame({"order_date": pd.to_datetime(["2026-01-01"])}))
    assert missing.value.code == "missing_field"
    with pytest.raises(AnalyticsDataError) as invalid:
        shipping_overview(pd.DataFrame({"order_date": ["2026-01-01"], "ship_date": ["2026-01-02"]}))
    assert invalid.value.code == "invalid_type"

    dated = pd.DataFrame(
        {"order_date": pd.to_datetime(["2026-01-01"]), "ship_date": pd.to_datetime(["2026-01-02"])}
    )
    enabled = available_capability_names(dated)
    assert "shipping" in enabled
    assert "sales" not in enabled
    assert "product" not in enabled
    assert "customer" not in enabled
    assert "discount" not in enabled
    assert "regional" not in enabled
    assert "profitability" not in enabled
    assert "shipping" in available_capability_names(dated.assign(ship_mode=["Ground"]).drop(columns=["ship_date"]))
    assert "shipping" not in available_capability_names(pd.DataFrame({"order_date": pd.to_datetime(["2026-01-01"])}))
    assert "shipping" not in available_capability_names(
        pd.DataFrame({"ship_date": pd.to_datetime(["2026-01-02"]), "sales": [5.0]})
    )


def test_same_day_sales_round_the_line_sum_once() -> None:
    frame = pd.DataFrame(
        {
            "order_id": ["O1", "O2"],
            "order_date": pd.to_datetime(["2026-01-01", "2026-01-02"]),
            "ship_date": pd.to_datetime(["2026-01-01", "2026-01-02"]),
            "ship_mode": ["Same Day", "Same Day"],
            "sales": [0.125, 0.125],
        }
    )
    total = float(shipping_mode_performance(frame).table["sales"].sum())
    assert total == pytest.approx(0.25)
    assert format_currency(total) == "$0.25"
    assert format_currency(0.125) != format_currency(total)


@optional_raw_sample
def test_same_day_sales_currency_matches_raw_superstore_sum() -> None:
    raw = Path(__file__).resolve().parents[1] / "data" / "raw" / "superstore.csv"
    table = pd.read_csv(raw, encoding="latin1", dtype=str)
    exact = sum((Decimal(value) for value in table.loc[table["Ship Mode"].eq("Same Day"), "Sales"]), Decimal("0"))
    assert exact == Decimal("128363.125")
    assert format_currency(exact) == "$128,363.13"


def test_input_frame_remains_unchanged() -> None:
    frame = _shop()
    before = frame.copy()
    shipping_overview(frame)
    shipping_mode_performance(frame)
    shipping_duration_distribution(frame)
    shipping_delay_analysis(frame)
    shipping_by_region(frame)
    shipping_by_customer_segment(frame)
    pd.testing.assert_frame_equal(frame, before)
