"""Evaluation contracts for later predictive models.

These functions score aligned arrays and describe chronological windows.
They do not train a model. Time-series windows are ordered; a random split
is not offered.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)

from src.predictive.exceptions import PredictiveDataError
from src.predictive.types import (
    ChronologicalSplit,
    ClassificationEvaluation,
    EvaluationPlan,
    ForecastWindow,
    MetricValue,
    RegressionEvaluation,
)


def evaluate_regression(actual: object, predicted: object) -> RegressionEvaluation:
    """Score a regression or forecast against actual values.

    Args:
        actual: Observed numeric values.
        predicted: Predicted values aligned to ``actual``.

    Returns:
        MAE, RMSE, MAPE, WAPE, and R². MAPE is withheld when an actual value
        is zero. R² is withheld when the sample is smaller than two or the
        actual values do not vary.

    Raises:
        PredictiveDataError: The inputs are empty, unequal in length, or not
            finite numbers.
    """
    observed, estimates = _aligned_numbers(actual, predicted)
    count = int(observed.size)
    zeros = int(np.isclose(observed, 0.0).sum())
    absolute_error = np.abs(observed - estimates)
    mae = float(mean_absolute_error(observed, estimates))
    rmse = float(np.sqrt(mean_squared_error(observed, estimates)))
    weight = float(np.abs(observed).sum())
    if weight == 0:
        wape = _metric("WAPE", None, count, "WAPE is undefined because the actual values sum to zero.")
    else:
        wape = _metric(
            "WAPE",
            float(absolute_error.sum() / weight),
            count,
            "WAPE divides total absolute error by total absolute actual value.",
        )
    nonzero = ~np.isclose(observed, 0.0)
    if zeros:
        mape = _metric(
            "MAPE",
            None,
            count,
            f"MAPE is not reported because {zeros} actual values are zero.",
        )
    else:
        mape = _metric(
            "MAPE",
            float(np.mean(absolute_error / np.abs(observed))),
            count,
            "MAPE averages absolute percentage error. Every actual value was non-zero.",
        )
    if int(nonzero.sum()) == 0:
        mape_nonzero = _metric(
            "MAPE excluding zeros",
            None,
            0,
            "No non-zero actual values remain.",
        )
    else:
        mape_nonzero = _metric(
            "MAPE excluding zeros",
            float(np.mean(absolute_error[nonzero] / np.abs(observed[nonzero]))),
            int(nonzero.sum()),
            "This MAPE uses only non-zero actual values. It is not the error on the full sample.",
        )
    return RegressionEvaluation(
        sample_count=count,
        zero_actual_count=zeros,
        mae=_metric("MAE", mae, count, "MAE is the average absolute error, in the same units as the actual values."),
        rmse=_metric("RMSE", rmse, count, "RMSE penalises large errors more than MAE. It uses the same units as the actual values."),
        mape=mape,
        mape_excluding_zeros=mape_nonzero,
        wape=wape,
        r2=_r2(observed, estimates, count),
    )


def evaluate_classification(
    actual: object,
    predicted: object,
    positive_scores: object | None = None,
) -> ClassificationEvaluation:
    """Score binary labels. The positive class is 1.

    Args:
        actual: Observed labels of 0 or 1.
        predicted: Predicted labels of 0 or 1, aligned to ``actual``.
        positive_scores: Optional scores for the positive class, used only
            for ROC-AUC. Class labels alone are not treated as a ranking.

    Returns:
        Accuracy, precision, recall, F1, ROC-AUC, and average precision when a
        ranking is valid.

    Raises:
        PredictiveDataError: The inputs are empty, misaligned, non-binary, or
            the scores are not finite.
    """
    observed, estimates = _aligned_labels(actual, predicted)
    count = int(observed.size)
    accuracy = float(accuracy_score(observed, estimates))
    precision = float(precision_score(observed, estimates, pos_label=1, zero_division=0))
    recall = float(recall_score(observed, estimates, pos_label=1, zero_division=0))
    f1 = float(f1_score(observed, estimates, pos_label=1, zero_division=0))
    class_note = None
    if len(set(observed.tolist())) < 2:
        class_note = "The actual labels contain one class, so precision, recall, and F1 are easy to misread."
    return ClassificationEvaluation(
        sample_count=count,
        accuracy=_metric("Accuracy", accuracy, count, "Accuracy is the share of labels that match."),
        precision=_metric("Precision", precision, count, class_note or "Precision uses positive class 1."),
        recall=_metric("Recall", recall, count, class_note or "Recall uses positive class 1."),
        f1=_metric("F1", f1, count, class_note or "F1 is the harmonic mean of precision and recall for class 1."),
        roc_auc=_roc_auc(observed, positive_scores, count),
        average_precision=_average_precision(observed, positive_scores, count),
    )


def chronological_split(
    frame: pd.DataFrame,
    period_column: str,
    horizon: int,
) -> ChronologicalSplit:
    """Split a sorted period table into an earlier train block and a later test block.

    Args:
        frame: A table with one time column. The object is not modified.
        period_column: Column that increases with time.
        horizon: Number of latest periods reserved for evaluation.

    Returns:
        Train rows whose period is strictly before every test period.

    Raises:
        PredictiveDataError: The horizon is not positive, the column is
            missing, or too few periods remain for a non-empty train block.
    """
    if not isinstance(horizon, int) or isinstance(horizon, bool) or horizon < 1:
        raise PredictiveDataError(
            "A forecast horizon must be a positive number of periods.",
            code="invalid_horizon",
        )
    if period_column not in frame.columns:
        raise PredictiveDataError(
            f"A chronological split needs {period_column}.",
            code="missing_field",
        )
    ordered = frame.sort_values(period_column, kind="mergesort").reset_index(drop=True)
    if len(ordered) <= horizon:
        raise PredictiveDataError(
            "The series is too short for this horizon. Training would be empty or would include the test periods.",
            code="insufficient_history",
        )
    train = ordered.iloc[:-horizon].copy()
    test = ordered.iloc[-horizon:].copy()
    if train[period_column].max() >= test[period_column].min():
        raise PredictiveDataError(
            "The time column is not strictly chronological, so the split would leak later periods into training.",
            code="leakage",
        )
    return ChronologicalSplit(train=train, test=test, horizon=horizon, period_column=period_column)


def rolling_origin_windows(period_count: int, *, min_train: int, horizon: int) -> tuple[ForecastWindow, ...]:
    """Return expanding chronological windows.

    Each window trains on a prefix and tests on the next ``horizon`` periods.
    The origin then moves forward by one period. No model is fitted.

    Args:
        period_count: Number of periods in a series that is already sorted.
        min_train: Smallest training prefix.
        horizon: Test length for every window.

    Returns:
        Windows whose test block starts where the training block ends.

    Raises:
        PredictiveDataError: The requested sizes are not positive.
    """
    _require_window_sizes(min_train, horizon)
    windows: list[ForecastWindow] = []
    train_end = min_train
    while train_end + horizon <= period_count:
        windows.append(
            ForecastWindow(
                train_end=train_end,
                test_start=train_end,
                test_stop=train_end + horizon,
                horizon=horizon,
                role="selection",
            )
        )
        train_end += 1
    return tuple(windows)


def evaluation_plan(period_count: int, *, min_train: int, horizon: int) -> EvaluationPlan:
    """Separate model-selection windows from the final evaluation window.

    Args:
        period_count: Number of sorted periods.
        min_train: Smallest training prefix inside the selection history.
        horizon: Shared forecast horizon.

    Returns:
        Selection windows built only on the prefix that ends where the final
        test begins, plus one final window.

    Raises:
        PredictiveDataError: The series cannot hold the final horizon after
            the minimum training length.
    """
    _require_window_sizes(min_train, horizon)
    if period_count < min_train + horizon:
        raise PredictiveDataError(
            "The series is too short for a final chronological evaluation at this horizon.",
            code="insufficient_history",
        )
    final_start = period_count - horizon
    final = ForecastWindow(
        train_end=final_start,
        test_start=final_start,
        test_stop=period_count,
        horizon=horizon,
        role="final_evaluation",
    )
    selection = rolling_origin_windows(final_start, min_train=min_train, horizon=horizon)
    return EvaluationPlan(selection_windows=selection, final_window=final)


def naive_baseline(history: object, horizon: int) -> np.ndarray:
    """Repeat the last observed value for ``horizon`` steps.

    Args:
        history: Past values only. Future actuals are not accepted.
        horizon: Number of steps to repeat.

    Returns:
        An array of length ``horizon``.

    Raises:
        PredictiveDataError: The history is empty or the horizon is invalid.
    """
    values = _history_values(history)
    _require_positive_horizon(horizon)
    return np.repeat(values[-1], horizon)


def seasonal_naive_baseline(history: object, horizon: int, season_length: int) -> np.ndarray:
    """Repeat the last completed season, using only past values.

    Args:
        history: Past values only.
        horizon: Number of steps to forecast.
        season_length: Number of periods in one season.

    Returns:
        Forecasts of length ``horizon``. A step beyond the last season uses
        the forecast already produced from earlier history, not a future actual.

    Raises:
        PredictiveDataError: The history is shorter than one season or the
            horizon is invalid.
    """
    values = list(_history_values(history))
    _require_positive_horizon(horizon)
    if not isinstance(season_length, int) or isinstance(season_length, bool) or season_length < 1:
        raise PredictiveDataError(
            "A seasonal baseline needs a season length of at least one period.",
            code="invalid_horizon",
        )
    if len(values) < season_length:
        raise PredictiveDataError(
            "A seasonal baseline needs at least one complete season of history.",
            code="insufficient_history",
        )
    for _step in range(horizon):
        values.append(values[-season_length])
    return np.asarray(values[-horizon:], dtype=float)


def require_same_horizon(left: int, right: int) -> None:
    """Require two forecasts to be compared at the same horizon.

    Args:
        left: Horizon of the first forecast.
        right: Horizon of the comparison forecast.

    Raises:
        PredictiveDataError: The horizons differ.
    """
    if left != right:
        raise PredictiveDataError(
            "Compare forecasts on the same horizon.",
            code="horizon_mismatch",
        )


def _aligned_numbers(actual: object, predicted: object) -> tuple[np.ndarray, np.ndarray]:
    observed = _numbers(actual, "Actual values")
    estimates = _numbers(predicted, "Predicted values")
    if observed.size == 0:
        raise PredictiveDataError("Evaluation needs at least one actual value.", code="empty_input")
    if observed.size != estimates.size:
        raise PredictiveDataError(
            "Actual and predicted values must have the same length.",
            code="invalid_input",
        )
    return observed, estimates


def _numbers(values: object, label: str) -> np.ndarray:
    try:
        array = np.asarray(values, dtype=float)
    except (TypeError, ValueError) as exc:
        raise PredictiveDataError(f"{label} must be numeric.", code="invalid_input") from exc
    if array.ndim != 1:
        raise PredictiveDataError(f"{label} must be a single sequence.", code="invalid_input")
    if array.size and not np.isfinite(array).all():
        raise PredictiveDataError(f"{label} must be finite numbers.", code="invalid_input")
    return array


def _aligned_labels(actual: object, predicted: object) -> tuple[np.ndarray, np.ndarray]:
    observed = _labels(actual, "Actual labels")
    estimates = _labels(predicted, "Predicted labels")
    if observed.size == 0:
        raise PredictiveDataError("Evaluation needs at least one actual label.", code="empty_input")
    if observed.size != estimates.size:
        raise PredictiveDataError(
            "Actual and predicted labels must have the same length.",
            code="invalid_input",
        )
    return observed, estimates


def _labels(values: object, label: str) -> np.ndarray:
    try:
        array = np.asarray(values)
    except (TypeError, ValueError) as exc:
        raise PredictiveDataError(f"{label} must be class labels.", code="invalid_input") from exc
    if array.ndim != 1:
        raise PredictiveDataError(f"{label} must be a single sequence.", code="invalid_input")
    if array.size == 0:
        return np.asarray([], dtype=int)
    try:
        numbers = array.astype(int)
    except (TypeError, ValueError) as exc:
        raise PredictiveDataError(f"{label} must be 0 or 1.", code="invalid_input") from exc
    if not np.isin(numbers, (0, 1)).all():
        raise PredictiveDataError(f"{label} must be 0 or 1.", code="invalid_input")
    return numbers


def _roc_auc(observed: np.ndarray, positive_scores: object | None, count: int) -> MetricValue:
    if positive_scores is None:
        return _metric(
            "ROC-AUC",
            None,
            count,
            "ROC-AUC needs scores for the positive class. Class labels alone are not a ranking.",
        )
    scores = _numbers(positive_scores, "Positive-class scores")
    if scores.size != observed.size:
        raise PredictiveDataError(
            "Positive-class scores must have one value for each actual label.",
            code="invalid_input",
        )
    if count < 2 or len(set(observed.tolist())) < 2:
        return _metric(
            "ROC-AUC",
            None,
            count,
            "ROC-AUC needs both classes and at least two samples.",
        )
    value = float(roc_auc_score(observed, scores))
    return _metric("ROC-AUC", value, count, "ROC-AUC ranks positive-class scores. It is not an accuracy.")


def _average_precision(observed: np.ndarray, positive_scores: object | None, count: int) -> MetricValue:
    if positive_scores is None:
        return _metric(
            "Average precision",
            None,
            count,
            "Average precision needs scores for the positive class. Class labels alone are not a ranking.",
        )
    scores = _numbers(positive_scores, "Positive-class scores")
    if scores.size != observed.size:
        raise PredictiveDataError(
            "Positive-class scores must have one value for each actual label.",
            code="invalid_input",
        )
    if count < 2 or len(set(observed.tolist())) < 2:
        return _metric(
            "Average precision",
            None,
            count,
            "Average precision needs both classes and at least two samples.",
        )
    value = float(average_precision_score(observed, scores))
    return _metric(
        "Average precision",
        value,
        count,
        "Average precision summarises the precision-recall curve. It is not an accuracy.",
    )


def _r2(observed: np.ndarray, estimates: np.ndarray, count: int) -> MetricValue:
    if count < 2:
        return _metric("R²", None, count, "R² is not reported for a single sample.")
    if float(np.var(observed)) == 0:
        return _metric("R²", None, count, "R² is undefined because the actual values do not vary.")
    value = float(r2_score(observed, estimates))
    return _metric("R²", value, count, "R² compares the predictions with the mean of the actual values. A negative value is worse than that mean.")


def _metric(name: str, value: float | None, sample_count: int, note: str | None) -> MetricValue:
    return MetricValue(name=name, value=value, sample_count=sample_count, note=note)


def _history_values(history: object) -> np.ndarray:
    values = _numbers(history, "History")
    if values.size == 0:
        raise PredictiveDataError("A baseline needs at least one past value.", code="insufficient_history")
    return values


def _require_positive_horizon(horizon: int) -> None:
    if not isinstance(horizon, int) or isinstance(horizon, bool) or horizon < 1:
        raise PredictiveDataError(
            "A forecast horizon must be a positive number of periods.",
            code="invalid_horizon",
        )


def _require_window_sizes(min_train: int, horizon: int) -> None:
    _require_positive_horizon(horizon)
    if not isinstance(min_train, int) or isinstance(min_train, bool) or min_train < 1:
        raise PredictiveDataError(
            "A chronological window needs at least one training period.",
            code="invalid_horizon",
        )
