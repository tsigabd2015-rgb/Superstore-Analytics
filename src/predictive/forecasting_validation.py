"""Expanding-window comparison that stops before the final holdout.

Every candidate that is eligible is scored on the same windows. A model that
cannot train on the shortest window is left out of the comparison rather than
scored on an easier set of later windows.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from src.predictive.config import PredictiveBudget
from src.predictive.evaluation import evaluate_regression, rolling_origin_windows
from src.predictive.forecasting_models import (
    BOOSTED_REGRESSORS,
    COMPLEXITY,
    can_train,
    exclusion_reason,
    forecast_candidates,
    forecast_model,
    required_training_length,
)
from src.predictive.types import ForecastWindow, ModelComparison, WindowForecastScore

PRIMARY_METRIC = "WAPE"
_TIE_DECIMALS = 8


def selection_windows(prefix_length: int, *, min_train: int, horizon: int) -> tuple[ForecastWindow, ...]:
    """Return expanding windows that end at the start of the final holdout."""
    return rolling_origin_windows(prefix_length, min_train=min_train, horizon=horizon)


def compare_models(
    values: np.ndarray,
    periods: pd.Series,
    windows: tuple[ForecastWindow, ...],
    *,
    season_length: int,
    non_negative: bool,
    budget: PredictiveBudget | None = None,
) -> tuple[tuple[ModelComparison, ...], tuple[WindowForecastScore, ...]]:
    """Score eligible models on identical selection windows.

    Args:
        values: Monthly sales, oldest first, with the final holdout removed.
        periods: Labels aligned to ``values``.
        windows: Expanding windows inside that prefix.
        season_length: Seasonal period in months.
        non_negative: Passed through to the forecasts.

    Returns:
        One comparison row per candidate and the window scores that support it.
    """
    shortest = windows[0].train_end
    longest = windows[-1].train_end
    rules = budget or PredictiveBudget()
    skipped = set(BOOSTED_REGRESSORS) if not rules.advanced_models else set()
    eligible = [
        model
        for model in forecast_candidates()
        if model not in skipped and can_train(model, longest, season_length)
    ]
    if not eligible:
        shared: tuple[ForecastWindow, ...] = ()
    else:
        shared_floor = max(required_training_length(model, season_length) for model in eligible)
        shared = tuple(window for window in windows if window.train_end >= shared_floor)
    comparisons: list[ModelComparison] = []
    scores: list[WindowForecastScore] = []
    evaluated = 0
    run_started = time.perf_counter()
    for model in forecast_candidates():
        started = time.perf_counter()
        skip = _budget_skip(model, rules, skipped, evaluated, run_started)
        if skip is not None:
            comparisons.append(
                ModelComparison(
                    model=model,
                    eligible=False,
                    window_count=0,
                    metrics=None,
                    mean_wape=None,
                    mean_mae=None,
                    exclusion_reason=skip,
                )
            )
            continue
        if model not in eligible:
            comparisons.append(
                ModelComparison(
                    model=model,
                    eligible=False,
                    window_count=0,
                    metrics=None,
                    mean_wape=None,
                    mean_mae=None,
                    exclusion_reason=exclusion_reason(model, longest, season_length),
                )
            )
            continue
        evaluated += 1
        window_metrics = []
        actual_parts: list[np.ndarray] = []
        predicted_parts: list[np.ndarray] = []
        pending_scores: list[WindowForecastScore] = []
        failed: str | None = None
        for window in shared:
            train = values[: window.train_end]
            actual = values[window.test_start : window.test_stop]
            try:
                predicted = forecast_model(
                    model,
                    train,
                    periods.iloc[: window.train_end],
                    periods.iloc[window.test_start : window.test_stop],
                    season_length=season_length,
                    non_negative=non_negative,
                    max_configurations=rules.max_hyperparameter_configurations,
                )
            except Exception as exc:
                failed = f"{model} failed: {exc.__class__.__name__}: {exc}"
                break
            metrics = evaluate_regression(actual, predicted)
            window_metrics.append(metrics)
            pending_scores.append(
                WindowForecastScore(
                    model=model,
                    train_end=window.train_end,
                    test_start=window.test_start,
                    test_stop=window.test_stop,
                    metrics=metrics,
                )
            )
            actual_parts.append(np.asarray(actual, dtype=float))
            predicted_parts.append(predicted)
        if failed is not None:
            comparisons.append(
                ModelComparison(
                    model=model,
                    eligible=False,
                    window_count=0,
                    metrics=None,
                    mean_wape=None,
                    mean_mae=None,
                    exclusion_reason=failed,
                )
            )
            continue
        scores.extend(pending_scores)
        pooled = evaluate_regression(np.concatenate(actual_parts), np.concatenate(predicted_parts))
        wapes = [item.wape.value for item in window_metrics if item.wape.value is not None]
        maes = [item.mae.value for item in window_metrics if item.mae.value is not None]
        comparisons.append(
            ModelComparison(
                model=model,
                eligible=True,
                window_count=len(shared),
                metrics=pooled,
                mean_wape=float(np.mean(wapes)) if wapes else None,
                mean_mae=float(np.mean(maes)) if maes else None,
                exclusion_reason=None,
                fit_seconds=time.perf_counter() - started,
            )
        )
    return tuple(comparisons), tuple(scores)


def select_model(comparison: tuple[ModelComparison, ...]) -> tuple[str | None, str]:
    """Choose the lowest mean WAPE. Equal scores keep the simpler model.

    Args:
        comparison: Rows from ``compare_models``.

    Returns:
        The selected name and the reason, or ``None`` when WAPE and MAE are
        both unavailable.
    """
    ranked = [item for item in comparison if item.eligible and item.mean_wape is not None]
    metric = PRIMARY_METRIC
    if not ranked:
        ranked = [item for item in comparison if item.eligible and item.mean_mae is not None]
        metric = "MAE"
    if not ranked:
        return None, "No candidate produced a defined WAPE or MAE on the selection windows."
    winner = min(ranked, key=lambda item: (_selection_value(item, metric), COMPLEXITY[item.model]))
    value = _selection_value(winner, metric)
    return winner.model, (
        f"{winner.model} has the lowest mean {metric} on the selection windows ({value:.6f}). "
        "Equal scores keep the simpler model. The final holdout was not used for this choice."
    )


def _budget_skip(
    model: str,
    budget: PredictiveBudget,
    skipped: set[str],
    evaluated: int,
    started: float,
) -> str | None:
    if model in skipped:
        return f"{model} was skipped because the training budget turns advanced models off."
    if budget.max_candidates is not None and evaluated >= budget.max_candidates:
        return f"{model} was skipped because the training budget allows {budget.max_candidates} candidates."
    if budget.max_fit_seconds is not None and time.perf_counter() - started >= budget.max_fit_seconds:
        return (
            f"{model} was skipped because the fitting time budget of {budget.max_fit_seconds:.0f} seconds was reached. "
            "The comparison is incomplete."
        )
    return None


def _selection_value(item: ModelComparison, metric: str) -> float:
    value = item.mean_wape if metric == PRIMARY_METRIC else item.mean_mae
    if value is None:
        return float("inf")
    return round(float(value), _TIE_DECIMALS)
