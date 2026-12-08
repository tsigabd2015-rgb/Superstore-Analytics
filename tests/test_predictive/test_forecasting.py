"""Monthly sales forecasts, chronological selection, and future dates."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.predictive.exceptions import PredictiveDataError
from src.predictive.forecasting import forecast_monthly_sales
from src.predictive.forecasting_models import can_train, forecast_model


def _monthly(values: list[float], start: str = "2024-01-01") -> pd.DataFrame:
    dates = pd.date_range(start, periods=len(values), freq="MS")
    return pd.DataFrame({"order_date": dates, "sales": values})


def test_regular_months_select_the_simpler_model_when_scores_tie() -> None:
    frame = _monthly([4.0] * 30)
    before = frame.copy()
    result = forecast_monthly_sales(frame, horizon=1, min_train=12)
    assert result.status == "forecast"
    assert result.selected_model == "naive"
    assert "final holdout was not used" in result.selection_reason
    naive = next(item for item in result.comparison if item.model == "naive")
    assert naive.mean_wape == pytest.approx(0)
    assert result.future["predicted_sales"].tolist() == [4.0]
    assert result.future["period"].tolist() == ["2026-07-01"]
    pd.testing.assert_frame_equal(frame, before)


def test_missing_months_require_an_explicit_fill() -> None:
    frame = pd.DataFrame(
        {
            "order_date": pd.to_datetime(["2026-01-15", "2026-03-15", "2026-04-15"]),
            "sales": [10.0, 5.0, 6.0],
        }
    )
    with pytest.raises(PredictiveDataError) as exc:
        forecast_monthly_sales(frame, horizon=1, min_train=1, season_length=1)
    assert exc.value.code == "missing_periods"
    filled = forecast_monthly_sales(frame, horizon=1, min_train=2, season_length=2, fill_missing=True)
    february = filled.history.series.loc[filled.history.series["period"].eq("2026-02-01")].iloc[0]
    assert february["sales"] == 0
    assert february["observed"] == False  # noqa: E712
    assert any("unobserved months were filled" in note for note in filled.warnings)


def test_genuine_zero_negative_and_undated_sales_keep_their_meaning() -> None:
    frame = pd.DataFrame(
        {
            "order_date": pd.to_datetime(["2024-01-10", "2024-02-10", "2024-03-10", None]),
            "sales": [0.0, -5.0, 8.0, 4.0],
        }
    )
    extra = _monthly([3.0] * 21, start="2024-04-01")
    combined = pd.concat([frame, extra], ignore_index=True)
    result = forecast_monthly_sales(combined, horizon=1, min_train=12)
    january = result.history.series.loc[result.history.series["period"].eq("2024-01-01")].iloc[0]
    february = result.history.series.loc[result.history.series["period"].eq("2024-02-01")].iloc[0]
    assert january["sales"] == 0
    assert january["observed"] == True  # noqa: E712
    assert february["sales"] == -5
    assert result.history.undated_sales == 4
    assert result.history.negative_sales_count == 1
    assert "2024-01-01" not in result.future["period"].tolist()


def test_empty_single_and_short_histories_do_not_select_a_model() -> None:
    empty = forecast_monthly_sales(
        pd.DataFrame({"order_date": pd.to_datetime([]), "sales": pd.Series([], dtype=float)}),
        horizon=1,
        min_train=1,
        season_length=1,
    )
    single = forecast_monthly_sales(_monthly([5.0]), horizon=1, min_train=1, season_length=1)
    short = forecast_monthly_sales(_monthly([1.0, 2.0, 3.0, 4.0]), horizon=1)
    for result in (empty, single, short):
        assert result.status == "insufficient_history"
        assert result.selected_model is None
        assert result.final_holdout is None
        assert result.future.empty


def test_baselines_and_regressions_use_only_past_values() -> None:
    history = np.arange(1, 25, dtype=float)
    periods = pd.Series(pd.date_range("2024-01-01", periods=24, freq="MS").strftime("%Y-%m-%d"))
    future = pd.Series(pd.date_range("2026-01-01", periods=3, freq="MS").strftime("%Y-%m-%d"))
    assert np.array_equal(forecast_model("naive", history, periods, future, season_length=12, non_negative=False), [24, 24, 24])
    seasonal = forecast_model("seasonal_naive", history, periods, future, season_length=12, non_negative=False)
    assert np.array_equal(seasonal, [13, 14, 15])
    trend = forecast_model("ridge_trend_season", history, periods, future, season_length=12, non_negative=False)
    lags = forecast_model("ridge_lags", history, periods, future, season_length=12, non_negative=False)
    first = forecast_model("forest_lags", history, periods, future, season_length=12, non_negative=False)
    second = forecast_model("forest_lags", history, periods, future, season_length=12, non_negative=False)
    assert len(trend) == len(lags) == len(first) == 3
    assert np.array_equal(first, second)
    early = forecast_model("naive", history[:20], periods.iloc[:20], future, season_length=12, non_negative=False)
    full = forecast_model("naive", history, periods, future, season_length=12, non_negative=False)
    assert early.tolist() == [20.0, 20.0, 20.0]
    assert full.tolist() == [24.0, 24.0, 24.0]
    assert not can_train("ridge_lags", 19, 12)
    assert can_train("ridge_lags", 20, 12)
    assert not can_train("forest_lags", 27, 12)


def test_negative_predictions_stay_negative_unless_clipping_is_requested() -> None:
    history = np.asarray([-5.0])
    periods = pd.Series(["2026-01-01"])
    future = pd.Series(["2026-02-01"])
    raw = forecast_model("naive", history, periods, future, season_length=12, non_negative=False)
    clipped = forecast_model("naive", history, periods, future, season_length=12, non_negative=True)
    assert raw.tolist() == [-5.0]
    assert clipped.tolist() == [0.0]


def test_selection_windows_stop_before_the_holdout_and_the_refit_sees_it() -> None:
    frame = _monthly([1.0, 1.0, 1.0, 1.0, 9.0])
    result = forecast_monthly_sales(frame, horizon=1, min_train=3, season_length=12)
    assert result.selected_model == "naive"
    assert result.final_holdout is not None
    assert result.final_holdout.actual == (9.0,)
    assert result.final_holdout.predicted == (1.0,)
    assert result.future["predicted_sales"].tolist() == [9.0]
    prefix = len(frame) - result.configuration.holdout_size
    for score in result.window_scores:
        assert score.train_end == score.test_start
        assert score.test_stop <= prefix
        assert score.metrics.sample_count == 1
    assert "seasonal_naive" in {item.model for item in result.comparison if not item.eligible}


def test_expanding_windows_share_one_horizon() -> None:
    result = forecast_monthly_sales(_monthly([float(index) for index in range(1, 31)]), horizon=2, min_train=12)
    ends = [score.train_end for score in result.window_scores if score.model == "naive"]
    assert ends == list(range(ends[0], ends[-1] + 1))
    assert ends[0] >= 12
    assert all(score.test_stop - score.test_start == 2 for score in result.window_scores)
    assert "naive" in {score.model for score in result.window_scores}
    assert "forest_lags" not in {score.model for score in result.window_scores}


def test_forecast_horizons_continue_after_the_last_history_month() -> None:
    frame = _monthly([2.0] * 40)
    last = "2027-04-01"
    for horizon in (1, 3, 6, 12):
        result = forecast_monthly_sales(frame, horizon=horizon, min_train=12)
        assert len(result.future) == horizon
        assert result.future["period"].tolist()[0] > last
        assert set(result.future["period"]).isdisjoint(set(result.history.series["period"]))
        assert result.future["predicted_sales"].tolist() == [2.0] * horizon


def test_invalid_horizon_and_missing_columns_raise() -> None:
    frame = _monthly([1.0] * 20)
    with pytest.raises(PredictiveDataError) as horizon_error:
        forecast_monthly_sales(frame, horizon=13)
    assert horizon_error.value.code == "invalid_horizon"
    with pytest.raises(PredictiveDataError) as missing:
        forecast_monthly_sales(pd.DataFrame({"sales": [1.0]}), horizon=1)
    assert missing.value.code == "missing_field"
