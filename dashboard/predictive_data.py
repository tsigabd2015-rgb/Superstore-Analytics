"""Monthly sales forecast figures for one canonical order-line table.

The forecast comes from ``forecast_monthly_sales``. This module chooses how
to present that result. It does not fit a second model and it does not import
Streamlit or Plotly.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from src.analytics.sales import sales_overview
from src.predictive.exceptions import PredictiveDataError
from src.predictive.forecasting import forecast_monthly_sales
from src.predictive.reliability import ReliabilityResult, assess_monthly_forecast, insufficient_result
from src.predictive.types import MetricValue, ModelComparison, MonthlyForecast

MODEL_LABELS: dict[str, str] = {
    "naive": "Naive",
    "seasonal_naive": "Seasonal naive",
    "ridge_trend_season": "Ridge trend and seasonality",
    "ridge_lags": "Ridge lag features",
    "forest_lags": "Random Forest lag features",
    "xgboost": "XGBoost",
    "lightgbm": "LightGBM",
    "catboost": "CatBoost",
}
MISSING_POLICIES: tuple[tuple[str, bool], ...] = (
    ("Reject missing months", False),
    ("Fill missing months with zero", True),
)
DEFAULT_HORIZON = 6
DEFAULT_SEASON = 12
DEFAULT_MISSING_POLICY = "Reject missing months"

_HOLDOUT_NOTE = "The final holdout was not used to select the model."
_UNAVAILABLE = "N/A"


@dataclass(frozen=True)
class ComparisonRow:
    """One candidate, using the engine score or an explicit exclusion."""

    model: str
    label: str
    eligible: bool
    selected: bool
    window_count: int
    mean_wape: float | None
    pooled_wape: float | None
    pooled_mae: float | None
    pooled_rmse: float | None
    pooled_mape: float | None
    pooled_r2: float | None
    exclusion_reason: str | None
    fit_seconds: float | None = None


@dataclass(frozen=True)
class HoldoutView:
    """Final-holdout metrics, separate from the selection score."""

    available: bool
    periods: tuple[str, ...]
    mae: float | None
    rmse: float | None
    wape: float | None
    mape: float | None
    r2: float | None
    explanation: str


@dataclass(frozen=True)
class ForecastView:
    """Display values for one dataset and forecast configuration."""

    status: str
    error_code: str | None
    error_message: str | None
    historical_sales: float | None
    observed_months: int | None
    horizon: int
    season_length: int
    fill_missing: bool
    selected_model: str | None
    selected_label: str | None
    selection_reason: str | None
    forecast_total: float | None
    history_periods: tuple[str, ...]
    history_sales: tuple[float | None, ...]
    future_periods: tuple[str, ...]
    future_sales: tuple[float, ...]
    comparison: tuple[ComparisonRow, ...]
    holdout: HoldoutView | None
    forecast_table: pd.DataFrame
    forecast_csv: str
    warnings: tuple[str, ...]
    reliability: ReliabilityResult


def forecast_cache_key(
    dataset_id: str, horizon: int, season_length: int, fill_missing: bool, budget_mode: str = "standard"
) -> str:
    """Return the cache key for one dataset and forecast configuration."""
    policy = "fill" if fill_missing else "reject"
    key = f"predictive|{dataset_id}|{horizon}|{season_length}|{policy}"
    if budget_mode != "standard":
        return key + "|" + budget_mode
    return key


def load_forecast(
    cache: dict[str, object],
    dataset_id: str,
    frame: pd.DataFrame,
    horizon: int,
    season_length: int,
    fill_missing: bool,
    budget: object | None = None,
) -> ForecastView:
    """Return a cached forecast view, building it when the key is new.

    The cache stores the display result, not the canonical table. A different
    dataset id, horizon, seasonal period, or missing-month policy is a
    different entry.
    """
    mode = "standard" if budget is None else getattr(budget, "mode", "standard")
    key = forecast_cache_key(dataset_id, horizon, season_length, fill_missing, mode)
    found = cache.get(key)
    if isinstance(found, ForecastView):
        return found
    view = build_forecast(frame, horizon, season_length, fill_missing, budget)
    cache[key] = view
    return view


def build_forecast(
    frame: pd.DataFrame,
    horizon: int = DEFAULT_HORIZON,
    season_length: int = DEFAULT_SEASON,
    fill_missing: bool = False,
    budget: object | None = None,
) -> ForecastView:
    """Build the predictive page for the whole canonical table.

    Args:
        frame: Canonical order lines. The object is not modified.
        horizon: Future months, from 1 to 12.
        season_length: Seasonal cycle in months.
        fill_missing: When ``True``, missing months are filled with unobserved
            zeros. The default leaves those gaps for the caller to resolve.

    Returns:
        Historical totals, model comparison, holdout metrics, and future rows.
        Expected data errors become ``status="error"`` instead of a traceback.
    """
    historical = _historical_sales(frame)
    try:
        result = forecast_monthly_sales(
            frame,
            horizon=horizon,
            season_length=season_length,
            fill_missing=fill_missing,
            budget=budget,
        )
    except PredictiveDataError as exc:
        return _error_view(historical, horizon, season_length, fill_missing, exc.code, str(exc))
    return _from_result(historical, result)


def comparison_frame(rows: tuple[ComparisonRow, ...]) -> pd.DataFrame:
    """Return the model table. Missing metrics are ``N/A``, not zero."""
    records = []
    for row in rows:
        records.append(
            {
                "Model": row.label,
                "Selected": "Yes" if row.selected else "No",
                "Validation windows": str(row.window_count) if row.eligible else _UNAVAILABLE,
                "Mean WAPE": _rate(row.mean_wape),
                "Pooled WAPE": _rate(row.pooled_wape),
                "Pooled MAE": _amount(row.pooled_mae),
                "Pooled RMSE": _amount(row.pooled_rmse),
                "Pooled MAPE": _rate(row.pooled_mape),
                "Pooled R²": _score(row.pooled_r2),
                "Training seconds": "" if getattr(row, "fit_seconds", None) is None else f"{row.fit_seconds:.2f}",
                "Note": row.exclusion_reason or "",
            }
        )
    return pd.DataFrame.from_records(records)


def format_amount(value: float | None) -> str:
    """Format a sales total the same way as the other analytics pages."""
    if value is None:
        return "Unavailable"
    return f"{value:,.2f}"


def format_metric(value: float | None, kind: str) -> str:
    """Format one holdout metric. ``kind`` is ``amount``, ``rate``, or ``score``."""
    if kind == "amount":
        return _amount(value)
    if kind == "rate":
        return _rate(value)
    return _score(value)


def _from_result(historical: float | None, result: MonthlyForecast) -> ForecastView:
    history = result.history.series
    periods, sales = _history_points(history)
    future = result.future
    table = _forecast_table(future)
    predictions = tuple(float(value) for value in future["predicted_sales"].tolist()) if not future.empty else ()
    labels = tuple(str(value) for value in future["period"].tolist()) if not future.empty else ()
    selected = result.selected_model
    return ForecastView(
        status=result.status,
        error_code=None,
        error_message=None,
        historical_sales=historical,
        observed_months=result.history.observed_period_count,
        horizon=result.configuration.horizon,
        season_length=result.configuration.season_length,
        fill_missing=result.configuration.fill_missing,
        selected_model=selected,
        selected_label=None if selected is None else MODEL_LABELS.get(selected, selected),
        selection_reason=result.selection_reason,
        forecast_total=None if result.status != "forecast" else float(sum(predictions)),
        history_periods=periods,
        history_sales=sales,
        future_periods=labels,
        future_sales=predictions,
        comparison=tuple(_comparison_row(row, selected) for row in result.comparison),
        holdout=_holdout(result),
        forecast_table=table,
        forecast_csv=table.to_csv(index=False),
        warnings=result.warnings,
        reliability=assess_monthly_forecast(result),
    )


def _error_view(
    historical: float | None,
    horizon: int,
    season_length: int,
    fill_missing: bool,
    code: str,
    message: str,
) -> ForecastView:
    empty = _forecast_table(pd.DataFrame(columns=["period", "predicted_sales", "selected_model"]))
    return ForecastView(
        status="error",
        error_code=code,
        error_message=message,
        historical_sales=historical,
        observed_months=None,
        horizon=horizon,
        season_length=season_length,
        fill_missing=fill_missing,
        selected_model=None,
        selected_label=None,
        selection_reason=None,
        forecast_total=None,
        history_periods=(),
        history_sales=(),
        future_periods=(),
        future_sales=(),
        comparison=(),
        holdout=None,
        forecast_table=empty,
        forecast_csv="",
        warnings=(),
        reliability=insufficient_result("Monthly sales forecasting", message),
    )


def _historical_sales(frame: pd.DataFrame) -> float | None:
    if "order_date" not in frame.columns or "sales" not in frame.columns:
        return None
    try:
        return sales_overview(frame).sales_total
    except (TypeError, ValueError):
        return None


def _history_points(series: pd.DataFrame) -> tuple[tuple[str, ...], tuple[float | None, ...]]:
    if series.empty:
        return (), ()
    ordered = series.sort_values("period", kind="mergesort")
    periods = tuple(str(value) for value in ordered["period"].tolist())
    sales: list[float | None] = []
    for observed, value in zip(ordered["observed"].tolist(), ordered["sales"].tolist(), strict=True):
        if bool(observed) and pd.notna(value):
            sales.append(float(value))
        else:
            sales.append(None)
    return periods, tuple(sales)


def _forecast_table(future: pd.DataFrame) -> pd.DataFrame:
    if future.empty:
        return pd.DataFrame(columns=["Forecast month", "Predicted sales", "Horizon"])
    return pd.DataFrame(
        {
            "Forecast month": future["period"].astype(str).tolist(),
            "Predicted sales": [float(value) for value in future["predicted_sales"].tolist()],
            "Horizon": list(range(1, len(future) + 1)),
        }
    )


def _comparison_row(row: ModelComparison, selected: str | None) -> ComparisonRow:
    metrics = row.metrics
    return ComparisonRow(
        model=row.model,
        label=MODEL_LABELS.get(row.model, row.model),
        eligible=row.eligible,
        selected=row.model == selected,
        window_count=row.window_count,
        mean_wape=row.mean_wape,
        pooled_wape=None if metrics is None else metrics.wape.value,
        pooled_mae=None if metrics is None else metrics.mae.value,
        pooled_rmse=None if metrics is None else metrics.rmse.value,
        pooled_mape=None if metrics is None else metrics.mape.value,
        pooled_r2=None if metrics is None else metrics.r2.value,
        exclusion_reason=row.exclusion_reason,
        fit_seconds=row.fit_seconds,
    )


def _holdout(result: MonthlyForecast) -> HoldoutView:
    holdout = result.final_holdout
    if holdout is None:
        return HoldoutView(False, (), None, None, None, None, None, result.selection_reason)
    metrics = holdout.metrics
    start, end = holdout.periods[0], holdout.periods[-1]
    span = start if start == end else f"{start} to {end}"
    return HoldoutView(
        True,
        holdout.periods,
        _value(metrics.mae),
        _value(metrics.rmse),
        _value(metrics.wape),
        _value(metrics.mape),
        _value(metrics.r2),
        f"{_HOLDOUT_NOTE} The reserved months are {span}.",
    )


def _value(metric: MetricValue) -> float | None:
    return metric.value


def _amount(value: float | None) -> str:
    if value is None:
        return _UNAVAILABLE
    return f"{value:,.2f}"


def _rate(value: float | None) -> str:
    if value is None:
        return _UNAVAILABLE
    return f"{value:.2%}"


def _score(value: float | None) -> str:
    if value is None:
        return _UNAVAILABLE
    return f"{value:.3f}"
