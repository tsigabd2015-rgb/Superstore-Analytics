"""Reliability checks for customer probabilities, thresholds, ranking, and two-stage sales."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.predictive.customer_models import (
    _calibration_split,
    _predict_two_stage,
    predict_customer_purchase,
    predict_future_customer_value,
)
from src.predictive.customer_reliability import platt_scale, probability_reliability, ranking_assessments, threshold_comparison
from tests.test_predictive.test_customer_prediction import _lines, _monthly_orders


def test_probability_scores_and_single_class_log_loss() -> None:
    perfect = probability_reliability([0, 1, 0, 1], [0.0, 1.0, 0.0, 1.0], calibrated=False)
    assert perfect.brier == pytest.approx(0.0, abs=1e-6)
    assert perfect.log_loss is not None
    single = probability_reliability([1, 1, 1], [0.2, 0.8, 0.4], calibrated=False)
    assert single.brier is not None
    assert single.log_loss is None
    assert "one class" in single.note


def test_calibration_returns_none_when_the_sample_is_small() -> None:
    assert platt_scale([0, 1, 0, 1], [0.2, 0.8, 0.3, 0.7], [0.4]) is None


def test_calibration_depends_only_on_its_own_labels() -> None:
    labels = np.array([0, 1] * 20)
    scores = np.linspace(0.05, 0.95, 40)
    target = np.array([0.2, 0.8])
    first = platt_scale(labels, scores, target)
    flipped = labels.copy()
    flipped[0] = 1
    second = platt_scale(flipped, scores, target)
    assert first is not None and second is not None
    assert not np.allclose(first, second)
    repeated = platt_scale(labels, scores, target)
    assert np.allclose(first, repeated)


def test_calibration_split_uses_later_training_dates_only() -> None:
    dates = pd.date_range("2020-01-01", periods=12, freq="MS")
    rows = []
    for stamp in dates:
        for index in range(10):
            rows.append(
                {
                    "observation_date": stamp,
                    "customer_id": f"C{index}",
                    "purchased": index % 2,
                }
            )
    train = pd.DataFrame(rows)
    base, calibration = _calibration_split(train)
    assert calibration is not None
    assert set(calibration["observation_date"]).isdisjoint(set(base["observation_date"]))
    assert calibration["observation_date"].min() > base["observation_date"].max()
    assert len(calibration) >= 30


def test_threshold_metrics_and_reporting_choice_ignore_a_fixed_half() -> None:
    actual = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    scores = np.array([0.05, 0.15, 0.25, 0.35, 0.55, 0.65, 0.75, 0.85])
    rows = threshold_comparison(actual, scores)
    half = next(row for row in rows if row.threshold == 0.5)
    assert half.precision == pytest.approx(1)
    assert half.recall == pytest.approx(1)
    assert half.specificity == pytest.approx(1)
    assert half.predicted_positive_rate == pytest.approx(0.5)
    assert any(row.reporting_choice for row in rows)
    empty = threshold_comparison([1, 1, 1], [0.2, 0.4, 0.6])
    assert empty == ()


def test_ranking_includes_ties_and_withholds_a_tiny_slice() -> None:
    actual = np.array([1, 0, 1, 0, 0, 0, 0, 0, 0, 0])
    scores = np.array([0.9, 0.9, 0.9, 0.2, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1])
    ids = [f"C{index}" for index in range(10)]
    top_10, top_20 = ranking_assessments(actual, scores, ids)
    assert top_10.selected_count == 3
    assert top_10.precision == pytest.approx(2 / 3)
    assert top_20.selected_count == 3
    assert top_20.precision == pytest.approx(2 / 3)
    assert top_20.lift == pytest.approx((2 / 3) / 0.2)
    assert top_20.note is not None and "tied" in top_20.note
    tiny = ranking_assessments([1, 0, 1], [0.9, 0.2, 0.1], ["A", "B", "C"])
    assert tiny[0].precision is None


def test_two_stage_changes_when_negative_sales_are_present() -> None:
    train = _sales_frame(zeros=20, positives=20, negative=None)
    changed = _sales_frame(zeros=19, positives=20, negative=-8.0)
    build = SimpleNamespace(feature_columns=("window_sales",))
    test = train.iloc[:2].copy()
    first = _predict_two_stage(train, test, build)
    second = _predict_two_stage(changed, test, build)
    assert len(first) == 2
    assert np.isfinite(first).all()
    assert not np.allclose(first, second)


def test_threshold_and_holdout_probabilities_ignore_holdout_labels() -> None:
    frame = _monthly_orders({"A": "repeat", "B": "once"}, end="2024-06-10")
    first = predict_customer_purchase(frame, observation_days=30, horizon_days=28, min_train_snapshots=1)
    extra_day = pd.Timestamp(first.final_holdout.observation_date) + pd.offsets.DateOffset(days=10)
    changed = pd.concat(
        [
            frame,
            _lines([{"order_id": "NEW", "order_date": extra_day, "customer_id": "B", "sales": 10.0}]),
        ],
        ignore_index=True,
    )
    second = predict_customer_purchase(changed, observation_days=30, horizon_days=28, min_train_snapshots=1)
    assert second.decision_threshold == first.decision_threshold
    assert second.threshold_comparison == first.threshold_comparison
    assert second.final_holdout.probabilities == first.final_holdout.probabilities


def test_repeated_fits_match_and_zero_targets_stay_in_the_holdout() -> None:
    customers = {f"A{index}": "repeat" for index in range(3)}
    customers.update({f"B{index}": "once" for index in range(3)})
    frame = _monthly_orders(customers, sales=10.0)
    before = frame.copy()
    first = predict_future_customer_value(frame, observation_days=30, horizon_days=28, min_train_snapshots=2)
    second = predict_future_customer_value(frame, observation_days=30, horizon_days=28, min_train_snapshots=2)
    assert first.selected_model == second.selected_model
    assert list(first.predictions["predicted_future_sales"]) == list(second.predictions["predicted_future_sales"])
    assert first.final_holdout is not None
    assert any(np.isclose(first.final_holdout.actual, 0))
    groups = {item.group: item.sample_count for item in first.group_scores}
    assert groups["zero"] > 0
    assert groups["positive"] > 0
    pd.testing.assert_frame_equal(frame, before)


def _sales_frame(*, zeros: int, positives: int, negative: float | None) -> pd.DataFrame:
    sales = [0.0] * zeros + [10.0] * positives
    if negative is not None:
        sales.append(negative)
    count = len(sales)
    return pd.DataFrame(
        {
            "future_sales": sales,
            "window_sales": np.linspace(1, 5, count),
            "customer_id": [f"C{index}" for index in range(count)],
            "observation_date": pd.Timestamp("2024-01-01"),
            "purchased": [1 if value > 0 else 0 for value in sales],
        }
    )
