"""Metric calculations and chronological evaluation windows."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.predictive.evaluation import (
    chronological_split,
    evaluate_classification,
    evaluate_regression,
    evaluation_plan,
    naive_baseline,
    require_same_horizon,
    rolling_origin_windows,
    seasonal_naive_baseline,
)
from src.predictive.exceptions import PredictiveDataError


def test_regression_metrics_match_known_errors() -> None:
    scores = evaluate_regression([1.0, 2.0, 3.0], [1.0, 2.0, 6.0])
    assert scores.sample_count == 3
    assert scores.mae.value == pytest.approx(1)
    assert scores.rmse.value == pytest.approx(3**0.5)
    assert scores.mape.value == pytest.approx((0 + 0 + 1) / 3)
    assert scores.wape.value == pytest.approx(3 / 6)
    assert scores.r2.value == pytest.approx(1 - 9 / 2)
    assert scores.zero_actual_count == 0


def test_mape_is_withheld_when_an_actual_value_is_zero() -> None:
    scores = evaluate_regression([0.0, 10.0], [1.0, 12.0])
    assert scores.mape.value is None
    assert scores.zero_actual_count == 1
    assert scores.mape_excluding_zeros.value == pytest.approx(0.2)
    assert scores.mape_excluding_zeros.sample_count == 1
    assert scores.wape.value == pytest.approx(0.3)
    assert "zero" in scores.mape.note


def test_wape_and_mape_are_undefined_when_every_actual_is_zero() -> None:
    scores = evaluate_regression([0.0, 0.0], [2.0, 4.0])
    assert scores.mape.value is None
    assert scores.mape_excluding_zeros.value is None
    assert scores.wape.value is None
    assert scores.mae.value == pytest.approx(3)


def test_r2_is_withheld_for_a_single_sample_and_a_constant_actual() -> None:
    single = evaluate_regression([5.0], [4.0])
    assert single.r2.value is None
    assert single.mae.value == pytest.approx(1)
    constant = evaluate_regression([2.0, 2.0], [2.0, 3.0])
    assert constant.r2.value is None
    assert "do not vary" in constant.r2.note


def test_empty_and_invalid_evaluation_inputs_raise() -> None:
    with pytest.raises(PredictiveDataError) as empty:
        evaluate_regression([], [])
    assert empty.value.code == "empty_input"
    with pytest.raises(PredictiveDataError) as mismatch:
        evaluate_regression([1.0], [1.0, 2.0])
    assert mismatch.value.code == "invalid_input"
    with pytest.raises(PredictiveDataError):
        evaluate_regression([1.0, float("nan")], [1.0, 1.0])
    with pytest.raises(PredictiveDataError) as labels:
        evaluate_classification([], [])
    assert labels.value.code == "empty_input"


def test_classification_metrics_and_roc_auc() -> None:
    scores = evaluate_classification([0, 1, 1, 0], [0, 1, 0, 0], positive_scores=[0.1, 0.9, 0.8, 0.2])
    assert scores.accuracy.value == pytest.approx(0.75)
    assert scores.precision.value == pytest.approx(1)
    assert scores.recall.value == pytest.approx(0.5)
    assert scores.f1.value == pytest.approx(2 / 3)
    assert scores.roc_auc.value == pytest.approx(1)
    assert scores.average_precision.value == pytest.approx(1)
    labels_only = evaluate_classification([0, 1], [0, 1])
    assert labels_only.roc_auc.value is None
    assert labels_only.average_precision.value is None
    one_class = evaluate_classification([1, 1], [1, 0], positive_scores=[0.6, 0.4])
    assert one_class.roc_auc.value is None
    assert one_class.average_precision.value is None


def test_chronological_split_keeps_the_future_out_of_training() -> None:
    frame = pd.DataFrame({"period": ["2026-01-01", "2026-01-03", "2026-01-02", "2026-01-04"], "sales": [1, 3, 2, 4]})
    before = frame.copy()
    split = chronological_split(frame, "period", horizon=1)
    assert list(split.train["period"]) == ["2026-01-01", "2026-01-02", "2026-01-03"]
    assert list(split.test["period"]) == ["2026-01-04"]
    assert split.train["period"].max() < split.test["period"].min()
    with pytest.raises(PredictiveDataError) as exc:
        chronological_split(frame, "period", horizon=4)
    assert exc.value.code == "insufficient_history"
    pd.testing.assert_frame_equal(frame, before)


def test_evaluation_plan_reserves_the_final_window() -> None:
    plan = evaluation_plan(10, min_train=4, horizon=2)
    assert plan.final_window.test_start == 8
    assert plan.final_window.horizon == 2
    assert plan.final_window.role == "final_evaluation"
    assert plan.selection_windows
    for window in plan.selection_windows:
        assert window.test_stop <= plan.final_window.test_start
        assert window.train_end == window.test_start
        assert window.horizon == plan.final_window.horizon
    windows = rolling_origin_windows(5, min_train=3, horizon=1)
    assert [(window.train_end, window.test_stop) for window in windows] == [(3, 4), (4, 5)]


def test_baselines_use_only_history_and_share_a_horizon() -> None:
    assert np.array_equal(naive_baseline([1.0, 2.0, 5.0], 3), np.array([5.0, 5.0, 5.0]))
    seasonal = seasonal_naive_baseline([1.0, 2.0, 3.0, 4.0], horizon=3, season_length=2)
    assert np.array_equal(seasonal, np.array([3.0, 4.0, 3.0]))
    require_same_horizon(3, 3)
    with pytest.raises(PredictiveDataError) as exc:
        require_same_horizon(3, 2)
    assert exc.value.code == "horizon_mismatch"
    with pytest.raises(PredictiveDataError):
        naive_baseline([], 1)
    with pytest.raises(PredictiveDataError):
        seasonal_naive_baseline([1.0, 2.0], horizon=1, season_length=4)
