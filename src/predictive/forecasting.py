"""Monthly sales forecasting for a canonical order-line table.

The final holdout is scored after the model is chosen. Future months are
produced by a refit on the full observed history, including that holdout.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.predictive.evaluation import evaluate_regression
from src.predictive.exceptions import PredictiveDataError
from src.predictive.forecasting_models import forecast_model
from src.predictive.forecasting_validation import (
    PRIMARY_METRIC,
    compare_models,
    select_model,
    selection_windows,
)
from src.predictive.preparation import prepare_sales_series
from src.predictive.types import (
    ForecastConfiguration,
    HoldoutEvaluation,
    ModelComparison,
    MonthlyForecast,
    SalesSeriesPreparation,
)

MIN_HORIZON = 1
MAX_HORIZON = 12
DEFAULT_HORIZON = 6
DEFAULT_SEASON = 12


def forecast_monthly_sales(
    frame: pd.DataFrame,
    *,
    horizon: int = DEFAULT_HORIZON,
    season_length: int = DEFAULT_SEASON,
    holdout_size: int | None = None,
    min_train: int | None = None,
    fill_missing: bool = False,
    non_negative: bool = False,
    budget: object | None = None,
) -> MonthlyForecast:
    """Forecast monthly sales and compare models on earlier windows only.

    Args:
        frame: Canonical order lines. The object is not modified.
        horizon: Future months to forecast, from 1 to 12. Selection windows
            and the final holdout use this same length.
        season_length: Months in one seasonal cycle. The default is 12.
        holdout_size: Latest months reserved from model selection. The default
            is ``horizon``. It must be at least ``horizon``.
        min_train: Smallest expanding training prefix. The default is the
            seasonal length.
        fill_missing: When ``True``, months with no transactions inside the
            observed span are filled with zero and marked unobserved.
            Forecasting does not fill those months on its own.
        non_negative: When ``True``, predictions below zero are clipped to
            zero after the model produces them.

    Returns:
        History, selection scores, the final holdout, and future months.
        ``status`` is ``insufficient_history`` when a selected-model score
        would not be meaningful. No prediction intervals are included.

    Raises:
        PredictiveDataError: The horizon or season is invalid, required
            columns are missing, or the monthly series has gaps that the
            caller has not chosen to fill.
    """
    _validate_settings(horizon, season_length, holdout_size, min_train)
    reserved = horizon if holdout_size is None else holdout_size
    if reserved < horizon:
        raise PredictiveDataError(
            "The final holdout must cover the forecast horizon.",
            code="invalid_horizon",
        )
    shortest = season_length if min_train is None else min_train
    configuration = ForecastConfiguration(
        horizon=horizon,
        season_length=season_length,
        holdout_size=reserved,
        min_train=shortest,
        fill_missing=fill_missing,
        non_negative=non_negative,
        primary_metric=PRIMARY_METRIC,
    )
    history = prepare_sales_series(frame, "month", fill_missing=fill_missing)
    if history.missing_period_count and not fill_missing:
        preview = ", ".join(history.missing_periods[:6])
        raise PredictiveDataError(
            "Monthly forecasting needs a regular series. "
            f"{history.missing_period_count} months have no transactions ({preview}). "
            "Pass fill_missing=True to insert zeros for those months. "
            "An inserted zero is not an observed sale.",
            code="missing_periods",
        )
    warnings = _history_warnings(history, non_negative)
    usable = _usable_series(history)
    if usable is None:
        return _insufficient(
            configuration,
            history,
            warnings,
            "The monthly series has no usable sales totals, so no model was scored.",
        )
    values, periods = usable
    if len(values) < shortest + reserved:
        return _insufficient(
            configuration,
            history,
            warnings,
            (
                f"{len(values)} monthly totals are too short for a training length of {shortest} "
                f"and a final holdout of {reserved}. No model was selected."
            ),
        )
    configurations = 2 if budget is None else int(getattr(budget, "max_hyperparameter_configurations", 2))
    prefix = len(values) - reserved
    windows = selection_windows(prefix, min_train=shortest, horizon=horizon)
    if not windows:
        return _insufficient(
            configuration,
            history,
            warnings,
            "The history before the final holdout cannot form an expanding validation window. No model was selected.",
        )
    comparison, window_scores = compare_models(
        values[:prefix],
        periods.iloc[:prefix],
        windows,
        season_length=season_length,
        non_negative=non_negative,
        budget=budget,  # type: ignore[arg-type]
    )
    selected, reason = select_model(comparison)
    if selected is None:
        return MonthlyForecast(
            status="insufficient_history",
            configuration=configuration,
            history=history,
            comparison=comparison,
            window_scores=window_scores,
            selected_model=None,
            selection_reason=reason,
            final_holdout=None,
            future=_empty_future(),
            warnings=warnings + (reason,),
        )
    holdout_periods = periods.iloc[prefix : prefix + horizon]
    holdout_actual = values[prefix : prefix + horizon]
    holdout_predicted = forecast_model(
        selected,
        values[:prefix],
        periods.iloc[:prefix],
        holdout_periods,
        season_length=season_length,
        non_negative=non_negative,
        max_configurations=configurations,
    )
    holdout = HoldoutEvaluation(
        model=selected,
        periods=tuple(str(label) for label in holdout_periods.tolist()),
        actual=tuple(float(value) for value in holdout_actual),
        predicted=tuple(float(value) for value in holdout_predicted),
        metrics=evaluate_regression(holdout_actual, holdout_predicted),
    )
    reference_holdouts = _reference_holdouts(
        comparison,
        values[:prefix],
        periods.iloc[:prefix],
        holdout_periods,
        holdout_actual,
        season_length=season_length,
        non_negative=non_negative,
    )
    future_labels = _future_labels(str(periods.iloc[-1]), horizon)
    future_predicted = forecast_model(
        selected,
        values,
        periods,
        pd.Series(future_labels),
        season_length=season_length,
        non_negative=non_negative,
        tune_history=values[:prefix],
        max_configurations=configurations,
    )
    future = pd.DataFrame(
        {
            "period": future_labels,
            "predicted_sales": future_predicted,
            "selected_model": selected,
        }
    )
    warnings = warnings + (
        "Prediction intervals are not part of this forecast.",
        "The selected model is preferred only for this history, horizon, and validation setup.",
    )
    for row in comparison:
        if row.exclusion_reason:
            warnings = warnings + (f"{row.model} was not compared. {row.exclusion_reason}",)
    return MonthlyForecast(
        status="forecast",
        configuration=configuration,
        history=history,
        comparison=comparison,
        window_scores=window_scores,
        selected_model=selected,
        selection_reason=reason,
        final_holdout=holdout,
        future=future,
        warnings=warnings,
        reference_holdouts=reference_holdouts,
    )


def _reference_holdouts(
    comparison: tuple[ModelComparison, ...],
    history: np.ndarray,
    history_periods: pd.Series,
    holdout_periods: pd.Series,
    holdout_actual: np.ndarray,
    *,
    season_length: int,
    non_negative: bool,
) -> tuple[HoldoutEvaluation, ...]:
    """Score the simple baselines once on the holdout. Selection does not use these scores."""
    rows: list[HoldoutEvaluation] = []
    for model in ("naive", "seasonal_naive"):
        if not any(item.model == model and item.eligible for item in comparison):
            continue
        predicted = forecast_model(
            model,
            history,
            history_periods,
            holdout_periods,
            season_length=season_length,
            non_negative=non_negative,
        )
        rows.append(
            HoldoutEvaluation(
                model=model,
                periods=tuple(str(label) for label in holdout_periods.tolist()),
                actual=tuple(float(value) for value in holdout_actual),
                predicted=tuple(float(value) for value in predicted),
                metrics=evaluate_regression(holdout_actual, predicted),
            )
        )
    return tuple(rows)


def _validate_settings(
    horizon: int,
    season_length: int,
    holdout_size: int | None,
    min_train: int | None,
) -> None:
    if not isinstance(horizon, int) or isinstance(horizon, bool) or not MIN_HORIZON <= horizon <= MAX_HORIZON:
        raise PredictiveDataError(
            "The monthly forecast horizon must be a whole number from 1 to 12.",
            code="invalid_horizon",
        )
    if not isinstance(season_length, int) or isinstance(season_length, bool) or season_length < 1:
        raise PredictiveDataError(
            "The seasonal period must be a positive number of months.",
            code="invalid_horizon",
        )
    if holdout_size is not None and (
        not isinstance(holdout_size, int) or isinstance(holdout_size, bool) or holdout_size < 1
    ):
        raise PredictiveDataError(
            "The final holdout must be a positive number of months.",
            code="invalid_horizon",
        )
    if min_train is not None and (not isinstance(min_train, int) or isinstance(min_train, bool) or min_train < 1):
        raise PredictiveDataError(
            "The minimum training length must be a positive number of months.",
            code="invalid_horizon",
        )


def _usable_series(history: SalesSeriesPreparation) -> tuple[np.ndarray, pd.Series] | None:
    series = history.series.sort_values("period", kind="mergesort").reset_index(drop=True)
    if series.empty or series["sales"].isna().any():
        return None
    values = series["sales"].to_numpy(dtype=float)
    if values.size == 0 or not np.isfinite(values).all():
        return None
    return values, series["period"].astype(str).reset_index(drop=True)


def _future_labels(last_period: str, horizon: int) -> list[str]:
    last = pd.Timestamp(last_period)
    return [(last + pd.DateOffset(months=step)).strftime("%Y-%m-%d") for step in range(1, horizon + 1)]


def _history_warnings(history: SalesSeriesPreparation, non_negative: bool) -> tuple[str, ...]:
    notes = [history.history_note]
    if history.undated_line_count:
        notes.append(
            f"{history.undated_line_count} undated lines stayed out of the monthly series."
        )
    if history.negative_sales_count:
        notes.append(f"{history.negative_sales_count} negative sales lines were kept in the monthly totals.")
    if history.fill_missing and history.missing_period_count:
        notes.append(
            f"{history.missing_period_count} unobserved months were filled with zero at the caller's request."
        )
    if non_negative:
        notes.append("Predictions below zero were clipped because non_negative was requested.")
    return tuple(notes)


def _insufficient(
    configuration: ForecastConfiguration,
    history: SalesSeriesPreparation,
    warnings: tuple[str, ...],
    reason: str,
) -> MonthlyForecast:
    return MonthlyForecast(
        status="insufficient_history",
        configuration=configuration,
        history=history,
        comparison=(),
        window_scores=(),
        selected_model=None,
        selection_reason=reason,
        final_holdout=None,
        future=_empty_future(),
        warnings=warnings + (reason,),
    )


def _empty_future() -> pd.DataFrame:
    return pd.DataFrame(columns=["period", "predicted_sales", "selected_model"])
