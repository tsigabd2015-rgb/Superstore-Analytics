"""Performance safeguards. These tests check equivalence and budgets, not wall-clock time."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from dashboard.customer_prediction_data import customer_cache_key, load_customer_predictions
from dashboard.predictive_data import forecast_cache_key, load_forecast
from dashboard.product_demand_data import product_cache_key
from src.predictive.config import PredictiveBudget, budget_for_mode
from src.predictive.customer_snapshots import _active_months, _calendar_months, build_customer_snapshots
from src.predictive.forecasting import forecast_monthly_sales
from src.predictive.forecasting_validation import compare_models, selection_windows
from src.predictive.preparation import _missing_month_labels
from src.predictive.product_demand import forecast_product_demand


def _monthly(values: list[float], start: str = "2024-01-01") -> pd.DataFrame:
    dates = pd.date_range(start, periods=len(values), freq="MS")
    return pd.DataFrame({"order_date": dates, "sales": values})


def _pandas_calendar_months(start: np.datetime64, stop: np.datetime64) -> int:
    return int(pd.Timestamp(stop).to_period("M").ordinal - pd.Timestamp(start).to_period("M").ordinal)


def test_calendar_month_counts_match_the_pandas_period_reference() -> None:
    starts = pd.date_range("2018-01-01", periods=24, freq="17D")
    stops = pd.date_range("2019-06-15", periods=24, freq="29D")
    for start, stop in zip(starts, stops, strict=True):
        left = np.datetime64(start.to_datetime64(), "ns")
        right = np.datetime64(stop.to_datetime64(), "ns")
        assert _calendar_months(left, right) == _pandas_calendar_months(left, right)
        assert _calendar_months(right, left) == _pandas_calendar_months(right, left)


def test_active_month_counts_match_the_pandas_period_reference() -> None:
    dates = pd.to_datetime(
        ["2024-01-31", "2024-01-01", "2024-02-29", "2024-02-01", "2024-12-31", "2024-12-01"]
    ).to_numpy(dtype="datetime64[ns]")
    expected = pd.Series(dates).dt.to_period("M").nunique()
    assert _active_months(dates) == expected
    assert _active_months(np.array([], dtype="datetime64[ns]")) == 0


def test_missing_month_labels_match_a_period_range() -> None:
    labels = ["2024-01-01", "2024-02-01", "2024-05-01"]
    expected = tuple(
        period.to_timestamp().strftime("%Y-%m-%d")
        for period in pd.period_range("2024-01", "2024-05", freq="M")
        if period.to_timestamp().strftime("%Y-%m-%d") not in set(labels)
    )
    assert _missing_month_labels(labels) == expected
    assert _missing_month_labels(["2024-03-01"]) == ()


def test_snapshot_targets_and_exclusions_follow_the_window_rules() -> None:
    frame = pd.DataFrame(
        [
            {"order_id": "A1", "order_date": "2024-01-10", "customer_id": "A", "sales": 10.0},
            {"order_id": "A2", "order_date": "2024-02-10", "customer_id": "A", "sales": 4.0},
            {"order_id": "A2", "order_date": "2024-02-10", "customer_id": "A", "sales": 4.0},
            {"order_id": "A3", "order_date": "2024-04-01", "customer_id": "A", "sales": -2.0},
            {"order_id": "A4", "order_date": "2024-05-01", "customer_id": "A", "sales": 0.0},
            {"order_id": "A5", "order_date": "2024-08-15", "customer_id": "A", "sales": 9.0},
            {"order_id": "AMB", "order_date": "2024-02-12", "customer_id": "A", "sales": 50.0},
            {"order_id": "AMB", "order_date": "2024-02-12", "customer_id": "B", "sales": 70.0},
            {"order_id": "MISS", "order_date": "2024-03-01", "customer_id": pd.NA, "sales": 8.0},
            {"order_id": "B1", "order_date": "2024-01-20", "customer_id": "B", "sales": 3.0},
        ]
    )
    frame["order_date"] = pd.to_datetime(frame["order_date"])
    before = frame.copy()
    built = build_customer_snapshots(frame, observation_days=60, horizon_days=90, min_train_snapshots=1)
    march = built.snapshots.loc[
        (built.snapshots["customer_id"] == "A") & (built.snapshots["observation_date"] == pd.Timestamp("2024-03-01"))
    ]
    assert len(march) == 1
    assert march["future_sales"].iloc[0] == pytest.approx(-2.0)
    assert int(march["purchased"].iloc[0]) == 1
    assert march["historical_sales"].iloc[0] == pytest.approx(18.0)
    assert built.quality.ambiguous_order_count == 1
    assert built.quality.missing_customer_id_lines == 1
    assert built.quality.duplicate_row_count == 1
    assert "B" in set(built.snapshots["customer_id"])
    assert built.snapshots["customer_id"].isna().sum() == 0
    pd.testing.assert_frame_equal(frame, before)


def test_repeated_snapshot_builds_match() -> None:
    frame = pd.DataFrame(
        {
            "order_id": ["1", "2", "3", "4"],
            "order_date": pd.to_datetime(["2024-01-05", "2024-03-05", "2024-06-05", "2024-09-05"]),
            "customer_id": ["A", "A", "A", "A"],
            "sales": [1.0, 2.0, 0.0, -1.0],
        }
    )
    first = build_customer_snapshots(frame, observation_days=90, horizon_days=60)
    second = build_customer_snapshots(frame, observation_days=90, horizon_days=60)
    pd.testing.assert_frame_equal(first.snapshots, second.snapshots)


def test_product_budget_skips_without_merging_identities() -> None:
    dates = pd.date_range("2024-01-01", periods=4, freq="MS")
    rows = []
    for product_id, name in (("P1", "Chair"), ("P2", "Lamp"), ("P3", "Paper"), ("P1", "Desk")):
        for stamp in dates:
            rows.append(
                {
                    "order_date": stamp,
                    "quantity": 1.0,
                    "product_id": product_id,
                    "product_name": name,
                }
            )
    frame = pd.DataFrame(rows)
    result = forecast_product_demand(
        frame,
        horizon=1,
        min_train=12,
        budget=PredictiveBudget(max_products=1, advanced_models=False),
    )
    codes = {item.product_id: item.reason_code for item in result.eligibility}
    assert result.forecast_product_count == 0
    assert "skipped_budget" in codes.values()
    assert "identity_conflict" in codes.values()
    assert len(result.identity_conflicts) == 1
    skipped = next(item for item in result.eligibility if item.reason_code == "skipped_budget")
    assert skipped.reason is not None and "not merged" in skipped.reason


def test_chronological_windows_are_stable() -> None:
    first = selection_windows(18, min_train=12, horizon=1)
    second = selection_windows(18, min_train=12, horizon=1)
    assert first == second
    assert first[-1].test_stop == 18
    assert all(item.test_start >= item.train_end for item in first)


def test_standard_cache_keys_stay_stable_and_change_with_settings() -> None:
    assert forecast_cache_key("dataset-a", 6, 12, False) == "predictive|dataset-a|6|12|reject"
    assert forecast_cache_key("dataset-a", 6, 12, False, "resource_constrained") != forecast_cache_key(
        "dataset-a", 6, 12, False
    )
    assert product_cache_key("one", 1, 12, 3, False) == "demand|one|1|12|3|reject"
    customer = customer_cache_key("dataset-a", 180, 90, "month", 0, 1, 3, None)
    assert customer == "customer|dataset-a|180|90|month|0|1|3|all"
    assert customer_cache_key("dataset-a", 180, 90, "month", 0, 1, 3, ("B",)) != customer
    assert customer_cache_key("dataset-a", 90, 90, "month", 0, 1, 3, None) != customer
    assert customer_cache_key("other", 180, 90, "month", 0, 1, 3, None) != customer


def test_a_repeated_forecast_load_reuses_the_cached_object() -> None:
    frame = _monthly([4.0] * 20)
    budget = PredictiveBudget(advanced_models=False)
    cache: dict[str, object] = {}
    first = load_forecast(cache, "dataset-a", frame, 1, 12, False, budget)
    second = load_forecast(cache, "dataset-a", frame, 1, 12, False, budget)
    third = load_forecast(cache, "dataset-a", frame, 2, 12, False, budget)
    assert first is second
    assert third is not first
    assert len(cache) == 2


def test_customer_display_settings_do_not_create_a_second_fit() -> None:
    dates = pd.date_range("2023-01-15", periods=14, freq="60D")
    frame = pd.DataFrame(
        {
            "order_id": [str(index) for index in range(len(dates))],
            "order_date": dates,
            "customer_id": ["A"] * len(dates),
            "sales": [5.0] * len(dates),
        }
    )
    budget = PredictiveBudget(advanced_models=False, max_hyperparameter_configurations=1)
    cache: dict[str, object] = {}
    first = load_customer_predictions(cache, "dataset-a", frame, budget=budget)
    second = load_customer_predictions(cache, "dataset-a", frame, budget=budget)
    assert first is second
    assert len(cache) == 1
    assert customer_cache_key("dataset-a", 180, 90, "month", 0, 1, 3, None) in cache


def test_candidate_and_time_budgets_are_reported_as_skips() -> None:
    frame = _monthly([3.0, 4.0, 5.0, 4.0] * 8)
    limited = forecast_monthly_sales(
        frame,
        horizon=1,
        min_train=12,
        budget=PredictiveBudget(max_candidates=1, advanced_models=False),
    )
    reasons = {item.model: item.exclusion_reason for item in limited.comparison}
    assert limited.comparison[0].model == "naive"
    assert limited.comparison[0].eligible
    assert reasons["seasonal_naive"] is not None
    assert "skipped" in reasons["seasonal_naive"]
    constrained = budget_for_mode("resource_constrained")
    skipped = forecast_monthly_sales(frame, horizon=1, min_train=12, budget=constrained)
    booster = next(item for item in skipped.comparison if item.model == "xgboost")
    assert booster.eligible is False
    assert booster.exclusion_reason is not None
    assert "skipped" in booster.exclusion_reason
    assert "failed" not in booster.exclusion_reason


def test_a_failed_candidate_does_not_remove_the_others(monkeypatch: pytest.MonkeyPatch) -> None:
    import src.predictive.forecasting_validation as validation

    real = validation.forecast_model

    def _forecast(*args: object, **kwargs: object) -> np.ndarray:
        if args[0] == "ridge_trend_season":
            raise RuntimeError("ridge broke")
        return real(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(validation, "forecast_model", _forecast)
    values = np.asarray([4.0] * 24, dtype=float)
    periods = pd.Series(pd.date_range("2024-01-01", periods=20, freq="MS").strftime("%Y-%m-%d"))
    windows = selection_windows(20, min_train=12, horizon=1)
    comparison, scores = compare_models(
        values[:20],
        periods,
        windows,
        season_length=12,
        non_negative=False,
        budget=PredictiveBudget(advanced_models=False),
    )
    by_model = {item.model: item for item in comparison}
    assert by_model["naive"].eligible
    assert by_model["ridge_trend_season"].eligible is False
    assert "failed" in (by_model["ridge_trend_season"].exclusion_reason or "")
    assert all(item.model != "ridge_trend_season" for item in scores)


def test_forecasts_are_reproducible_and_leave_the_source_and_holdout_alone() -> None:
    frame = _monthly([2.0, 3.0, 4.0, 5.0] * 8)
    before = frame.copy()
    budget = PredictiveBudget(advanced_models=False)
    first = forecast_monthly_sales(frame, horizon=1, min_train=12, budget=budget)
    second = forecast_monthly_sales(frame, horizon=1, min_train=12, budget=budget)
    assert first.selected_model == second.selected_model
    assert first.future["predicted_sales"].tolist() == second.future["predicted_sales"].tolist()
    assert first.final_holdout is not None
    holdout_start = len(frame) - 1
    assert all(item.test_stop <= holdout_start for item in first.window_scores)
    pd.testing.assert_frame_equal(frame, before)
