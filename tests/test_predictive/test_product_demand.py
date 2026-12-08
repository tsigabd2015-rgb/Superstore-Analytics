"""Product demand forecasts from synthetic monthly quantities."""

from __future__ import annotations

import pandas as pd
import pytest

from src.predictive.exceptions import PredictiveDataError
from src.predictive.product_demand import forecast_product_demand


def _months(count: int, quantity: float, product_id: str, name: str, start: str = "2024-01-01") -> pd.DataFrame:
    dates = pd.date_range(start, periods=count, freq="MS")
    return pd.DataFrame(
        {
            "order_date": dates,
            "product_id": product_id,
            "product_name": name,
            "category": "Furniture",
            "sub_category": "Chairs",
            "quantity": quantity,
        }
    )


def test_constant_product_matches_the_holdout_and_refit_rule() -> None:
    frame = _months(5, 1.0, "A", "Chair")
    frame.loc[4, "quantity"] = 9.0
    before = frame.copy()
    result = forecast_product_demand(frame, horizon=1, season_length=12, min_train=3)
    pd.testing.assert_frame_equal(frame, before)
    assert result.status == "forecast"
    assert result.forecast_product_count == 1
    selection = result.selections[0]
    assert selection.selected_model == "naive"
    assert "final holdout was not used" in selection.selection_reason
    assert result.holdouts[0].periods == ("2024-05-01",)
    assert result.holdouts[0].mae == pytest.approx(8.0)
    assert result.forecasts["forecast_month"].tolist() == ["2024-06-01"]
    assert result.forecasts["predicted_quantity"].tolist() == pytest.approx([9.0])
    assert result.forecasts["horizon"].tolist() == [1]
    assert set(result.forecasts["forecast_month"]).isdisjoint(result.history["period"])
    assert result.history["period"].tolist()[-1] < result.forecasts["forecast_month"].iloc[0]


def test_products_stay_separate_and_short_history_is_reported() -> None:
    long = _months(24, 2.0, "A", "Chair")
    short = _months(2, 5.0, "B", "Desk")
    frame = pd.concat([long, short], ignore_index=True)
    result = forecast_product_demand(frame, horizon=6, season_length=12, min_train=12)
    assert result.forecasts["product_id"].unique().tolist() == ["A"]
    assert set(result.forecasts["predicted_quantity"]) == {2.0}
    short_row = next(item for item in result.eligibility if item.product_id == "B")
    assert short_row.eligible is False
    assert short_row.reason_code == "insufficient_history"
    assert short_row.observed_months == 2
    assert short_row.category == "Furniture"
    models = {score.model for score in result.model_scores if score.product_id == "A"}
    assert {"naive", "seasonal_naive", "ridge_trend_season"} <= models
    blocked = next(score for score in result.model_scores if score.model == "forest_lags")
    assert blocked.eligible is False
    assert blocked.mae is None


def test_missing_months_zero_quantity_negatives_and_undated_lines() -> None:
    dates = list(pd.date_range("2024-01-01", periods=20, freq="MS"))
    del dates[1]
    frame = pd.DataFrame(
        {
            "order_date": dates + [pd.NaT],
            "product_id": ["A"] * 20,
            "product_name": ["Chair"] * 20,
            "quantity": [4.0] * 17 + [0.0, -5.0, 7.0],
        }
    )
    frame.loc[frame.index[-1], "product_id"] = "A"
    rejected = forecast_product_demand(frame, horizon=1, season_length=2, min_train=2)
    chair = next(item for item in rejected.eligibility if item.product_id == "A")
    assert chair.reason_code == "missing_periods"
    assert chair.eligible is False
    assert rejected.forecasts.empty
    filled = forecast_product_demand(frame, horizon=1, season_length=2, min_train=2, fill_missing=True)
    history = filled.history
    gap = history.loc[history["period"].eq("2024-02-01")].iloc[0]
    assert bool(gap["observed"]) is False
    assert gap["quantity"] == 0.0
    zero = history.loc[history["quantity"].eq(0.0) & history["observed"].astype(bool)]
    assert not zero.empty
    assert filled.eligibility[0].negative_quantity_periods >= 1
    assert filled.undated_quantity == pytest.approx(7.0)
    assert "2024-01-01" not in set(filled.forecasts["forecast_month"]) if not filled.forecasts.empty else True
    assert pd.isna(frame.loc[frame.index[-1], "order_date"])
    sparse = pd.DataFrame(
        {
            "order_date": pd.to_datetime(["2024-01-01", "2026-01-01"]),
            "product_id": ["A", "A"],
            "product_name": ["Chair", "Chair"],
            "quantity": [1.0, 1.0],
        }
    )
    sparse_result = forecast_product_demand(sparse, horizon=1, season_length=1, min_train=1, fill_missing=True)
    assert sparse_result.eligibility[0].reason_code == "missing_periods"
    assert sparse_result.forecasts.empty


def test_conflicting_identities_are_not_forecast_together() -> None:
    dates = pd.date_range("2024-01-01", periods=4, freq="MS")
    frame = pd.DataFrame(
        {
            "order_date": list(dates) * 3 + [dates[0], pd.NaT],
            "product_id": ["P1"] * 4 + ["P1"] * 4 + ["P2"] * 4 + [pd.NA, pd.NA],
            "product_name": ["Chair"] * 4 + ["Stool"] * 4 + ["Lamp"] * 4 + ["Desk", pd.NA],
            "quantity": 1.0,
        }
    )
    before = frame.copy()
    result = forecast_product_demand(frame, horizon=1, season_length=2, min_train=2)
    pd.testing.assert_frame_equal(frame, before)
    assert any(conflict.field == "product_id" and conflict.value == "P1" for conflict in result.identity_conflicts)
    conflicted = next(item for item in result.eligibility if item.product_id == "P1")
    assert conflicted.reason_code == "identity_conflict"
    assert conflicted.eligible is False
    assert "P1" not in set(result.forecasts["product_id"].dropna())
    assert "Desk" in set(result.eligibility[index].product_name for index in range(len(result.eligibility)))
    unidentified = [item for item in result.eligibility if item.product_id is None and item.product_name is None]
    assert unidentified == []
    assert result.excluded_line_count >= 5


def test_name_only_products_and_filters_do_not_merge_blank_ids() -> None:
    dates = pd.date_range("2024-01-01", periods=6, freq="MS")
    named = pd.DataFrame(
        {
            "order_date": list(dates) + list(dates) + [pd.NaT, pd.NaT],
            "product_name": ["Chair"] * 6 + ["Desk"] * 6 + [pd.NA, pd.NA],
            "quantity": [1.0] * 12 + [3.0, 4.0],
        }
    )
    result = forecast_product_demand(named, horizon=1, season_length=2, min_train=3)
    names = {item.product_name for item in result.eligibility}
    assert names == {"Chair", "Desk"}
    assert result.forecast_product_count == 2
    filtered = forecast_product_demand(named, horizon=1, season_length=2, min_train=3, product_names=["Desk"])
    assert {item.product_name for item in filtered.eligibility} == {"Desk"}
    pd.testing.assert_frame_equal(named, named.copy())
    with pytest.raises(PredictiveDataError) as missing:
        forecast_product_demand(pd.DataFrame({"order_date": dates, "sales": 1.0}))
    assert missing.value.code == "missing_field"
    with pytest.raises(PredictiveDataError):
        forecast_product_demand(named, horizon=13)


def test_a_missing_id_joins_one_safe_name_and_an_ambiguous_name_stays_out() -> None:
    dates = pd.date_range("2024-01-01", periods=6, freq="MS")
    attached = pd.DataFrame(
        {
            "order_date": list(dates) + [dates[0]],
            "product_id": ["P1"] * 6 + [pd.NA],
            "product_name": ["Chair"] * 7,
            "quantity": [1.0] * 6 + [4.0],
        }
    )
    joined = forecast_product_demand(attached, horizon=1, season_length=2, min_train=3)
    assert [item.product_id for item in joined.eligibility] == ["P1"]
    january = joined.history.loc[joined.history["period"].eq("2024-01-01"), "quantity"]
    assert january.iloc[0] == pytest.approx(5.0)
    assert joined.holdouts[0].periods == ("2024-06-01",)
    assert "final holdout was not used" in joined.selections[0].selection_reason

    ambiguous = pd.DataFrame(
        {
            "order_date": list(dates) + list(dates) + [dates[0]],
            "product_id": ["P1"] * 6 + ["P2"] * 6 + [pd.NA],
            "product_name": ["Chair"] * 13,
            "quantity": 1.0,
        }
    )
    split = forecast_product_demand(ambiguous, horizon=1, season_length=2, min_train=3)
    assert {item.product_id for item in split.eligibility} == {"P1", "P2"}
    assert split.excluded_line_count >= 1
    assert any(conflict.field == "product_name" and conflict.value == "Chair" for conflict in split.identity_conflicts)
    assert split.forecast_product_count == 2


def test_horizons_and_one_product_filter() -> None:
    frame = pd.concat(
        [_months(40, 4.0, "A", "Chair"), _months(40, 8.0, "B", "Desk")],
        ignore_index=True,
    )
    before = frame.copy()
    for horizon in (1, 3, 6, 12):
        result = forecast_product_demand(frame, horizon=horizon, season_length=12)
        assert len(result.forecasts) == horizon * 2
        assert result.forecasts["forecast_month"].min() > result.history["period"].max()
    selected = forecast_product_demand(frame, horizon=1, product_ids=["B"])
    pd.testing.assert_frame_equal(frame, before)
    assert selected.forecasts["product_id"].unique().tolist() == ["B"]
    assert selected.forecasts["predicted_quantity"].iloc[0] == pytest.approx(8.0)
    assert selected.predicted_quantity_total == pytest.approx(8.0)
