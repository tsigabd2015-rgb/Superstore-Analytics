"""Monthly sales forecasts from history that is already in the past.

Lag and rolling features are built from values before the month being
predicted. Calendar features use the month being predicted, which is known
before that month's sales are known. Scalers are fitted on training rows only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from src.predictive.advanced_models import (
    BOOSTED_REGRESSORS,
    availability_note,
    fit_regressor,
    package_availability,
    predict_regressor,
    select_regressor_parameters,
)
from src.predictive.evaluation import naive_baseline, seasonal_naive_baseline

MODEL_NAMES: tuple[str, ...] = (
    "naive",
    "seasonal_naive",
    "ridge_trend_season",
    "ridge_lags",
    "forest_lags",
)
COMPLEXITY: dict[str, int] = {
    name: index for index, name in enumerate((*MODEL_NAMES, *BOOSTED_REGRESSORS))
}
LAGS: tuple[int, ...] = (1, 2, 3, 6, 12)
MIN_RIDGE_LAG_ROWS = 8
MIN_FOREST_LAG_ROWS = 16
MIN_TREND_ROWS = 14

_FOREST = RandomForestRegressor(
    n_estimators=100,
    max_depth=4,
    min_samples_leaf=2,
    random_state=0,
)


def forecast_candidates() -> tuple[str, ...]:
    """Core models plus every boosting regressor, installed or not."""
    return (*MODEL_NAMES, *BOOSTED_REGRESSORS)


def can_train(model: str, train_length: int, season_length: int) -> bool:
    """Return whether ``model`` has enough past months in one training window."""
    if model in BOOSTED_REGRESSORS and package_availability()[model] is not None:
        return False
    return train_length >= required_training_length(model, season_length)


def required_training_length(model: str, season_length: int) -> int:
    """Return the training months ``model`` needs before it can be fitted."""
    if model == "naive":
        return 1
    if model == "seasonal_naive":
        return season_length
    if model == "ridge_trend_season":
        return MIN_TREND_ROWS
    if model == "ridge_lags":
        return max(LAGS) + MIN_RIDGE_LAG_ROWS
    if model in {"forest_lags", *BOOSTED_REGRESSORS}:
        return max(LAGS) + MIN_FOREST_LAG_ROWS
    return 10**9


def exclusion_reason(model: str, train_length: int, season_length: int) -> str:
    """Explain why a candidate is left out of model selection."""
    if model == "seasonal_naive":
        return (
            f"Seasonal naive needs at least {season_length} training months. "
            f"The longest selection window has {train_length}."
        )
    if model == "ridge_trend_season":
        return (
            f"Trend and seasonality regression needs at least {MIN_TREND_ROWS} training months. "
            f"The longest selection window has {train_length}."
        )
    if model == "ridge_lags":
        return (
            f"Lag regression needs at least {max(LAGS) + MIN_RIDGE_LAG_ROWS} training months. "
            f"The longest selection window has {train_length}."
        )
    if model == "forest_lags":
        return (
            f"Random forest lag regression needs at least {max(LAGS) + MIN_FOREST_LAG_ROWS} training months. "
            f"The longest selection window has {train_length}."
        )
    if model in BOOSTED_REGRESSORS:
        if package_availability()[model] is not None:
            return availability_note(model)
        return (
            f"{model} lag regression needs at least {max(LAGS) + MIN_FOREST_LAG_ROWS} training months. "
            f"The longest selection window has {train_length}."
        )
    return f"{model} is not available for a training length of {train_length}."


def forecast_model(
    model: str,
    history: np.ndarray,
    history_periods: pd.Series,
    future_periods: pd.Series,
    *,
    season_length: int,
    non_negative: bool,
    tune_history: np.ndarray | None = None,
    max_configurations: int = 2,
) -> np.ndarray:
    """Forecast ``len(future_periods)`` months from past sales only.

    Args:
        model: One name from ``MODEL_NAMES``.
        history: Observed or explicitly filled sales, oldest first.
        history_periods: Period labels aligned to ``history``.
        future_periods: Period labels to forecast, after the history.
        season_length: Seasonal naive period, in months.
        non_negative: When ``True``, clip each prediction at zero after it is made.

    Returns:
        One prediction per future period.
    """
    horizon = len(future_periods)
    if model == "naive":
        predicted = naive_baseline(history, horizon)
    elif model == "seasonal_naive":
        predicted = seasonal_naive_baseline(history, horizon, season_length)
    elif model == "ridge_trend_season":
        predicted = _forecast_trend(history, history_periods, future_periods)
    elif model in {"ridge_lags", "forest_lags", *BOOSTED_REGRESSORS}:
        predicted = _forecast_lags(
            history, horizon, kind=model, tune_history=tune_history, max_configurations=max_configurations
        )
    else:
        raise ValueError(f"Unknown forecasting model: {model}")
    if non_negative:
        predicted = np.maximum(predicted, 0.0)
    return np.asarray(predicted, dtype=float)


def _forecast_trend(
    history: np.ndarray,
    history_periods: pd.Series,
    future_periods: pd.Series,
) -> np.ndarray:
    origin = pd.Timestamp(history_periods.iloc[0])
    train_x = _trend_matrix(history_periods, origin)
    scaler = StandardScaler()
    fitted = scaler.fit_transform(train_x)
    model = Ridge(alpha=1.0)
    model.fit(fitted, history)
    future_x = scaler.transform(_trend_matrix(future_periods, origin))
    return model.predict(future_x)


def _trend_matrix(periods: pd.Series, origin: pd.Timestamp) -> np.ndarray:
    stamps = pd.to_datetime(periods)
    elapsed = (stamps.dt.year - origin.year) * 12 + (stamps.dt.month - origin.month)
    month = stamps.dt.month.to_numpy()
    dummies = np.eye(12, dtype=float)[month - 1][:, 1:]
    return np.column_stack([elapsed.to_numpy(dtype=float), dummies])


def _forecast_lags(
    history: np.ndarray,
    horizon: int,
    *,
    kind: str,
    tune_history: np.ndarray | None = None,
    max_configurations: int = 2,
) -> np.ndarray:
    values = [float(value) for value in history]
    train_x, target = _lag_matrix(values)
    scaler = StandardScaler()
    fitted = scaler.fit_transform(train_x)
    if kind == "forest_lags":
        model = RandomForestRegressor(
            n_estimators=_FOREST.n_estimators,
            max_depth=_FOREST.max_depth,
            min_samples_leaf=_FOREST.min_samples_leaf,
            random_state=0,
        )
        model.fit(fitted, target)
        predict = model.predict
    elif kind in BOOSTED_REGRESSORS:
        parameters = _lag_parameters(kind, values, tune_history, max_configurations=max_configurations)
        fitted_model = fit_regressor(
            kind, fitted, target, parameters=parameters, max_configurations=max_configurations
        )
        predict = lambda row: predict_regressor(fitted_model, row)  # noqa: E731
    else:
        model = Ridge(alpha=1.0)
        model.fit(fitted, target)
        predict = model.predict
    extended = list(values)
    predicted: list[float] = []
    for _step in range(horizon):
        row = scaler.transform(_lag_row(extended).reshape(1, -1))
        estimate = float(predict(row)[0])
        predicted.append(estimate)
        extended.append(estimate)
    return np.asarray(predicted, dtype=float)


def _lag_matrix(values: list[float]) -> tuple[np.ndarray, np.ndarray]:
    rows = [_lag_row(values[:index]) for index in range(max(LAGS), len(values))]
    targets = [values[index] for index in range(max(LAGS), len(values))]
    return np.vstack(rows), np.asarray(targets, dtype=float)


def _lag_parameters(
    kind: str,
    values: list[float],
    tune_history: np.ndarray | None,
    max_configurations: int = 2,
) -> dict[str, float | int] | None:
    """Choose parameters on earlier months when the final fit also sees the holdout."""
    if tune_history is None or len(tune_history) >= len(values):
        return None
    tune_values = [float(value) for value in tune_history]
    if len(tune_values) <= max(LAGS):
        return None
    tune_x, tune_y = _lag_matrix(tune_values)
    tune_fitted = StandardScaler().fit_transform(tune_x)
    return select_regressor_parameters(kind, tune_fitted, tune_y, max_configurations=max_configurations)


def _lag_row(history: list[float]) -> np.ndarray:
    features = [history[-lag] for lag in LAGS]
    features.append(float(np.mean(history[-3:])))
    features.append(float(np.mean(history[-12:])))
    return np.asarray(features, dtype=float)
