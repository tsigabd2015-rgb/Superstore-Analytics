"""Aggregation, gaps, product identities, and leakage checks."""

from __future__ import annotations

import pandas as pd
import pytest

from src.predictive.exceptions import PredictiveDataError
from src.predictive.preparation import (
    FORECAST_MIN_OBSERVED_PERIODS,
    HOLDOUT_MIN_OBSERVED_PERIODS,
    prepare_product_demand,
    prepare_sales_series,
)


def _dated_sales() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "order_date": pd.to_datetime(["2026-01-01", "2026-01-03", None]),
            "sales": [10.0, 5.0, 7.0],
        }
    )


def test_daily_aggregation_lists_missing_periods_and_keeps_undated_sales() -> None:
    frame = _dated_sales()
    before = frame.copy()
    prepared = prepare_sales_series(frame, "day")
    assert prepared.observed_period_count == 2
    assert prepared.missing_period_count == 1
    assert prepared.missing_periods == ("2026-01-02",)
    assert list(prepared.series["period"]) == ["2026-01-01", "2026-01-03"]
    assert prepared.series["sales"].sum() == 15
    assert prepared.series["observed"].all()
    assert prepared.undated_line_count == 1
    assert prepared.undated_sales == 7
    assert prepared.observed_start.isoformat() == "2026-01-01"
    assert prepared.observed_end.isoformat() == "2026-01-03"
    assert not prepared.fill_missing
    pd.testing.assert_frame_equal(frame, before)


def test_fill_missing_is_explicit_and_does_not_change_observed_sales() -> None:
    prepared = prepare_sales_series(_dated_sales(), "day", fill_missing=True)
    gap = prepared.series.loc[prepared.series["period"].eq("2026-01-02")].iloc[0]
    assert gap["sales"] == 0
    assert gap["observed"] == False  # noqa: E712
    assert prepared.series.loc[prepared.series["observed"], "sales"].sum() == 15
    assert "not evidence that demand was zero" in prepared.history_note


def test_weekly_and_monthly_aggregation_preserve_sales() -> None:
    frame = pd.DataFrame(
        {
            "order_date": pd.to_datetime(["2026-01-05", "2026-01-20", "2026-03-02"]),
            "sales": [4.0, 6.0, 8.0],
        }
    )
    weekly = prepare_sales_series(frame, "week")
    monthly = prepare_sales_series(frame, "month")
    assert weekly.observed_period_count == 3
    assert weekly.series["sales"].sum() == 18
    assert weekly.missing_period_count > 0
    assert list(monthly.series["period"]) == ["2026-01-01", "2026-03-01"]
    assert monthly.missing_periods == ("2026-02-01",)
    assert monthly.series["sales"].sum() == 18


def test_negative_and_zero_sales_stay_in_the_total() -> None:
    frame = pd.DataFrame(
        {
            "order_date": pd.to_datetime(["2026-01-01", "2026-01-01", "2026-01-01"]),
            "sales": [-4.0, 0.0, 10.0],
        }
    )
    prepared = prepare_sales_series(frame, "day")
    assert prepared.series["sales"].iloc[0] == 6
    assert prepared.negative_sales_count == 1
    assert prepared.zero_sales_count == 1
    assert prepared.missing_sales_count == 0


def test_missing_sales_are_not_summed_as_zero() -> None:
    frame = pd.DataFrame(
        {"order_date": pd.to_datetime(["2026-01-01", "2026-01-01"]), "sales": [8.0, None]}
    )
    prepared = prepare_sales_series(frame, "day")
    assert prepared.series["sales"].iloc[0] == 8
    assert prepared.missing_sales_count == 1
    assert prepared.series["line_count"].iloc[0] == 2


def test_single_date_and_short_history_are_not_ready_to_forecast() -> None:
    single = prepare_sales_series(
        pd.DataFrame({"order_date": pd.to_datetime(["2026-04-01"]), "sales": [3.0]}),
        "day",
    )
    assert single.observed_period_count == 1
    assert not single.holdout_possible
    assert not single.ready_for_forecasting
    short = prepare_sales_series(
        pd.DataFrame(
            {
                "order_date": pd.date_range("2026-01-01", periods=HOLDOUT_MIN_OBSERVED_PERIODS, freq="D"),
                "sales": [1.0, 1.0, 1.0],
            }
        ),
        "day",
    )
    assert short.holdout_possible
    assert not short.ready_for_forecasting
    long = prepare_sales_series(
        pd.DataFrame(
            {
                "order_date": pd.date_range("2026-01-01", periods=FORECAST_MIN_OBSERVED_PERIODS, freq="D"),
                "sales": [1.0] * FORECAST_MIN_OBSERVED_PERIODS,
            }
        ),
        "day",
    )
    assert long.ready_for_forecasting
    assert "does not guarantee" in long.history_note


def test_empty_history_and_unknown_frequency() -> None:
    empty = prepare_sales_series(
        pd.DataFrame({"order_date": pd.to_datetime([]), "sales": pd.Series([], dtype=float)}),
        "month",
    )
    assert empty.observed_period_count == 0
    assert empty.series.empty
    assert not empty.ready_for_forecasting
    with pytest.raises(PredictiveDataError) as exc:
        prepare_sales_series(_dated_sales(), "quarter")
    assert exc.value.code == "invalid_frequency"


def test_a_later_sale_does_not_change_an_earlier_period() -> None:
    base = pd.DataFrame(
        {"order_date": pd.to_datetime(["2026-01-01", "2026-01-02"]), "sales": [10.0, 4.0]}
    )
    extended = pd.concat(
        [base, pd.DataFrame({"order_date": pd.to_datetime(["2026-02-01"]), "sales": [500.0]})],
        ignore_index=True,
    )
    before = prepare_sales_series(base, "day")
    after = prepare_sales_series(extended, "day")
    january = before.series.loc[before.series["period"].eq("2026-01-01"), "sales"].iloc[0]
    still = after.series.loc[after.series["period"].eq("2026-01-01"), "sales"].iloc[0]
    assert january == still == 10
    assert after.series.loc[after.series["period"].eq("2026-02-01"), "sales"].iloc[0] == 500


def test_conflicting_product_identities_are_not_merged() -> None:
    frame = pd.DataFrame(
        {
            "order_date": pd.to_datetime(["2026-01-01", "2026-01-01", "2026-01-03"]),
            "product_id": ["P1", "P1", "P1"],
            "product_name": ["Chair", "Stool", "Chair"],
            "quantity": [1.0, 4.0, 2.0],
        }
    )
    before = frame.copy()
    prepared = prepare_product_demand(frame, "day")
    pairs = list(zip(prepared.series["product_id"], prepared.series["product_name"], prepared.series["quantity"]))
    assert ("P1", "Chair", 1.0) in pairs
    assert ("P1", "Stool", 4.0) in pairs
    assert ("P1", "Chair", 2.0) in pairs
    assert prepared.series["quantity"].sum() == 7
    assert any(conflict.value == "P1" and conflict.other_values == ("Chair", "Stool") for conflict in prepared.identity_conflicts)
    assert prepared.missing_period_count == 1
    pd.testing.assert_frame_equal(frame, before)


def test_product_name_alone_and_requested_product_gaps() -> None:
    frame = pd.DataFrame(
        {
            "order_date": pd.to_datetime(["2026-01-01", "2026-01-03"]),
            "product_name": ["Tea", "Tea"],
            "quantity": [2.0, 5.0],
        }
    )
    prepared = prepare_product_demand(frame, "day", fill_missing=True)
    assert prepared.identity_fields == ("product_name",)
    gap = prepared.series.loc[prepared.series["period"].eq("2026-01-02")].iloc[0]
    assert gap["quantity"] == 0
    assert gap["observed"] == False  # noqa: E712
    assert gap["product_name"] == "Tea"
    assert prepared.series.loc[prepared.series["observed"], "quantity"].sum() == 7


def test_product_preparation_requires_an_identifier_and_keeps_negative_quantity() -> None:
    with pytest.raises(PredictiveDataError) as exc:
        prepare_product_demand(
            pd.DataFrame({"order_date": pd.to_datetime(["2026-01-01"]), "quantity": [1.0]}),
            "day",
        )
    assert exc.value.code == "missing_field"
    frame = pd.DataFrame(
        {
            "order_date": pd.to_datetime(["2026-01-01", "2026-01-01"]),
            "product_id": ["P1", "P1"],
            "quantity": [-2.0, None],
        }
    )
    prepared = prepare_product_demand(frame, "day")
    assert prepared.series["quantity"].iloc[0] == -2
    assert prepared.negative_quantity_count == 1
    assert prepared.missing_quantity_count == 1
