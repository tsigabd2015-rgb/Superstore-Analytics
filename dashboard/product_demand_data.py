"""Product demand figures for one canonical order-line table.

The forecast comes from ``forecast_product_demand``. This module chooses which
products to show. It does not fit a second model and it does not import
Streamlit or Plotly.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from dashboard.predictive_data import MODEL_LABELS, format_metric
from src.predictive.exceptions import PredictiveDataError
from src.predictive.product_demand import forecast_product_demand
from src.predictive.types import ProductDemandForecast, ProductEligibility

DEFAULT_MIN_TRAIN = 12
ALL_PRODUCTS = "All"

_UNAVAILABLE = "N/A"


@dataclass(frozen=True)
class ProductCatalog:
    """Full-catalog product demand result for one configuration."""

    status: str
    error_code: str | None
    error_message: str | None
    horizon: int
    season_length: int
    min_train: int
    fill_missing: bool
    identified: int
    eligible: int
    forecasted: int
    excluded: int
    conflicts: int
    missing_periods: int
    insufficient_history: int
    negative_quantity_products: int
    result: ProductDemandForecast | None
    warnings: tuple[str, ...]


@dataclass(frozen=True)
class ProductFocus:
    """One selected product's history, forecast, scores, and exports."""

    matched: int
    forecasted: int
    product_id: str | None
    product_name: str | None
    category: str | None
    sub_category: str | None
    selected_model: str | None
    selected_label: str | None
    selection_reason: str | None
    history_periods: tuple[str, ...]
    history_quantity: tuple[float | None, ...]
    future_periods: tuple[str, ...]
    future_quantity: tuple[float, ...]
    model_table: pd.DataFrame
    holdout_periods: tuple[str, ...]
    holdout_mae: float | None
    holdout_rmse: float | None
    holdout_wape: float | None
    holdout_mape: float | None
    holdout_r2: float | None
    forecast_table: pd.DataFrame
    eligibility_table: pd.DataFrame
    forecast_csv: str
    eligibility_csv: str
    conflict_csv: str
    model_csv: str
    holdout_csv: str


def product_cache_key(
    dataset_id: str,
    horizon: int,
    season_length: int,
    min_train: int,
    fill_missing: bool,
    budget_mode: str = "standard",
) -> str:
    """Return the cache key for one full-catalog product forecast.

    Product id, name, category, and sub-category filters are applied to this
    stored result. They do not create a second model run and they do not drop
    products from the catalog counts.
    """
    policy = "fill" if fill_missing else "reject"
    key = f"demand|{dataset_id}|{horizon}|{season_length}|{min_train}|{policy}"
    if budget_mode != "standard":
        return key + "|" + budget_mode
    return key


def load_product_catalog(
    cache: dict[str, object],
    dataset_id: str,
    frame: pd.DataFrame,
    horizon: int,
    season_length: int,
    min_train: int,
    fill_missing: bool,
    budget: object | None = None,
) -> ProductCatalog:
    """Return a cached full-catalog view, building it when the key is new."""
    mode = "standard" if budget is None else getattr(budget, "mode", "standard")
    key = product_cache_key(dataset_id, horizon, season_length, min_train, fill_missing, mode)
    found = cache.get(key)
    if isinstance(found, ProductCatalog):
        return found
    catalog = build_product_catalog(frame, horizon, season_length, min_train, fill_missing, budget)
    cache[key] = catalog
    return catalog


def build_product_catalog(
    frame: pd.DataFrame,
    horizon: int = 6,
    season_length: int = 12,
    min_train: int = DEFAULT_MIN_TRAIN,
    fill_missing: bool = False,
    budget: object | None = None,
) -> ProductCatalog:
    """Forecast every safe product. The canonical table is not modified.

    The minimum training length stays at the value the caller passes. This
    function does not lower it to make more products eligible.
    """
    try:
        result = forecast_product_demand(
            frame,
            horizon=horizon,
            season_length=season_length,
            min_train=min_train,
            fill_missing=fill_missing,
            budget=budget,
        )
    except PredictiveDataError as exc:
        return ProductCatalog(
            status="error",
            error_code=exc.code,
            error_message=str(exc),
            horizon=horizon,
            season_length=season_length,
            min_train=min_train,
            fill_missing=fill_missing,
            identified=0,
            eligible=0,
            forecasted=0,
            excluded=0,
            conflicts=0,
            missing_periods=0,
            insufficient_history=0,
            negative_quantity_products=0,
            result=None,
            warnings=(),
        )
    rows = result.eligibility
    return ProductCatalog(
        status=result.status,
        error_code=None,
        error_message=None,
        horizon=result.configuration.horizon,
        season_length=result.configuration.season_length,
        min_train=result.configuration.min_train,
        fill_missing=result.configuration.fill_missing,
        identified=len(rows),
        eligible=sum(item.eligible for item in rows),
        forecasted=result.forecast_product_count,
        excluded=sum(not item.eligible for item in rows),
        conflicts=sum(item.reason_code == "identity_conflict" for item in rows),
        missing_periods=sum(item.reason_code == "missing_periods" for item in rows),
        insufficient_history=sum(item.reason_code == "insufficient_history" for item in rows),
        negative_quantity_products=sum(item.negative_quantity_periods > 0 for item in rows),
        result=result,
        warnings=result.warnings,
    )


def present_product_selection(
    catalog: ProductCatalog,
    *,
    product_id: str = "",
    product_name: str = "",
    category: str = ALL_PRODUCTS,
    sub_category: str = ALL_PRODUCTS,
    focus: tuple[str | None, str | None] | None = None,
) -> ProductFocus:
    """Return the selected products from a catalog result.

    Blank text and ``All`` keep every product. Summary counts on the catalog
    stay complete. The chart and model tables follow this selection.
    """
    result = catalog.result
    if result is None:
        empty = _empty_focus()
        return empty
    chosen = tuple(
        item
        for item in result.eligibility
        if _matches(item, product_id.strip(), product_name.strip(), category, sub_category)
    )
    keys = {_key(item.product_id, item.product_name) for item in chosen}
    forecasts = _filter_frame(result.forecasts, keys)
    scores = tuple(item for item in result.model_scores if _key(item.product_id, item.product_name) in keys)
    holdouts = tuple(item for item in result.holdouts if _key(item.product_id, item.product_name) in keys)
    selections = tuple(item for item in result.selections if _key(item.product_id, item.product_name) in keys)
    history = _filter_frame(result.history, keys)
    forecasted_keys = [_key(item.product_id, item.product_name) for item in selections]
    target = focus if focus in forecasted_keys else (forecasted_keys[0] if forecasted_keys else None)
    focused = next((item for item in chosen if _key(item.product_id, item.product_name) == target), None)
    periods, quantities = _history_points(history, target)
    future = forecasts.loc[_frame_key(forecasts).eq(_label(target))] if target is not None and not forecasts.empty else forecasts.iloc[0:0]
    if target is None:
        future = forecasts.iloc[0:0]
    model_table = _model_table(tuple(item for item in scores if _key(item.product_id, item.product_name) == target))
    holdout = next((item for item in holdouts if _key(item.product_id, item.product_name) == target), None)
    selection = next((item for item in selections if _key(item.product_id, item.product_name) == target), None)
    forecast_table = _forecast_table(forecasts)
    eligibility_table = _eligibility_table(chosen)
    return ProductFocus(
        matched=len(chosen),
        forecasted=len(forecasted_keys),
        product_id=None if focused is None else focused.product_id,
        product_name=None if focused is None else focused.product_name,
        category=None if focused is None else focused.category,
        sub_category=None if focused is None else focused.sub_category,
        selected_model=None if selection is None else selection.selected_model,
        selected_label=None if selection is None else MODEL_LABELS.get(selection.selected_model, selection.selected_model),
        selection_reason=None if selection is None else selection.selection_reason,
        history_periods=periods,
        history_quantity=quantities,
        future_periods=tuple(future["forecast_month"].astype(str)) if not future.empty else (),
        future_quantity=tuple(float(value) for value in future["predicted_quantity"]) if not future.empty else (),
        model_table=model_table,
        holdout_periods=() if holdout is None else holdout.periods,
        holdout_mae=None if holdout is None else holdout.mae,
        holdout_rmse=None if holdout is None else holdout.rmse,
        holdout_wape=None if holdout is None else holdout.wape,
        holdout_mape=None if holdout is None else holdout.mape,
        holdout_r2=None if holdout is None else holdout.r2,
        forecast_table=forecast_table,
        eligibility_table=eligibility_table,
        forecast_csv=forecast_table.to_csv(index=False),
        eligibility_csv=eligibility_table.to_csv(index=False),
        conflict_csv=_conflict_table(result, keys).to_csv(index=False),
        model_csv=_model_table(scores).to_csv(index=False),
        holdout_csv=_holdout_table(holdouts).to_csv(index=False),
    )


def category_choices(catalog: ProductCatalog) -> tuple[str, ...]:
    """Return category names present on the catalog, with ``All`` first."""
    return _choices(catalog, "category")


def sub_category_choices(catalog: ProductCatalog) -> tuple[str, ...]:
    """Return sub-category names present on the catalog, with ``All`` first."""
    return _choices(catalog, "sub_category")


def forecast_product_labels(focus_rows: pd.DataFrame) -> tuple[str, ...]:
    """Return one label per forecasted product in a selection."""
    if focus_rows.empty:
        return ()
    labels = []
    seen: set[str] = set()
    for product_id, product_name in zip(focus_rows["product_id"], focus_rows["product_name"], strict=True):
        label = _display_label(None if pd.isna(product_id) else str(product_id), None if pd.isna(product_name) else str(product_name))
        if label not in seen:
            seen.add(label)
            labels.append(label)
    return tuple(labels)


def _choices(catalog: ProductCatalog, field: str) -> tuple[str, ...]:
    if catalog.result is None:
        return (ALL_PRODUCTS,)
    values = sorted({getattr(item, field) for item in catalog.result.eligibility if getattr(item, field)})
    return (ALL_PRODUCTS, *values)


def _matches(item: ProductEligibility, product_id: str, product_name: str, category: str, sub_category: str) -> bool:
    if product_id and (item.product_id or "") != product_id:
        return False
    if product_name and (item.product_name or "") != product_name:
        return False
    if category != ALL_PRODUCTS and (item.category or "") != category:
        return False
    if sub_category != ALL_PRODUCTS and (item.sub_category or "") != sub_category:
        return False
    return True


def _history_points(
    history: pd.DataFrame,
    target: tuple[str | None, str | None] | None,
) -> tuple[tuple[str, ...], tuple[float | None, ...]]:
    if target is None or history.empty:
        return (), ()
    rows = history.loc[_frame_key(history).eq(_label(target))].sort_values("period", kind="mergesort")
    periods = tuple(str(value) for value in rows["period"])
    quantities: list[float | None] = []
    for observed, value in zip(rows["observed"], rows["quantity"], strict=True):
        quantities.append(float(value) if bool(observed) and pd.notna(value) else None)
    return periods, tuple(quantities)


def _filter_frame(frame: pd.DataFrame, keys: set[tuple[str | None, str | None]]) -> pd.DataFrame:
    if frame.empty:
        return frame.copy()
    labels = {_label(key) for key in keys}
    return frame.loc[_frame_key(frame).isin(labels)].reset_index(drop=True)


def _frame_key(frame: pd.DataFrame) -> pd.Series:
    product_id = frame["product_id"] if "product_id" in frame.columns else pd.Series([pd.NA] * len(frame))
    product_name = frame["product_name"] if "product_name" in frame.columns else pd.Series([pd.NA] * len(frame))
    return pd.Series(
        [_label((None if pd.isna(left) else str(left), None if pd.isna(right) else str(right))) for left, right in zip(product_id, product_name, strict=True)],
        index=frame.index,
    )


def _key(product_id: str | None, product_name: str | None) -> tuple[str | None, str | None]:
    return product_id, product_name


def _label(value: tuple[str | None, str | None] | None) -> str:
    if value is None:
        return ""
    product_id, product_name = value
    return f"{product_id or ''}|{product_name or ''}"


def _display_label(product_id: str | None, product_name: str | None) -> str:
    if product_id and product_name:
        return f"{product_id} · {product_name}"
    return product_id or product_name or "Unnamed product"


def _eligibility_table(rows: tuple[ProductEligibility, ...]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "Product ID": item.product_id,
                "Product name": item.product_name,
                "Category": item.category,
                "Sub-category": item.sub_category,
                "Observed months": item.observed_months,
                "First month": item.first_month,
                "Last month": item.last_month,
                "Total quantity": item.total_quantity,
                "Missing periods": len(item.missing_periods),
                "Negative quantity periods": item.negative_quantity_periods,
                "Eligible": "Yes" if item.eligible else "No",
                "Reason code": item.reason_code,
                "Reason": item.reason or "",
            }
            for item in rows
        ],
        columns=[
            "Product ID",
            "Product name",
            "Category",
            "Sub-category",
            "Observed months",
            "First month",
            "Last month",
            "Total quantity",
            "Missing periods",
            "Negative quantity periods",
            "Eligible",
            "Reason code",
            "Reason",
        ],
    )


def _forecast_table(frame: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "Product ID",
        "Product name",
        "Category",
        "Sub-category",
        "Forecast month",
        "Predicted quantity",
        "Horizon",
        "Selected model",
    ]
    if frame.empty:
        return pd.DataFrame(columns=columns)
    return pd.DataFrame(
        {
            "Product ID": frame["product_id"].tolist(),
            "Product name": frame["product_name"].tolist(),
            "Category": frame["category"].tolist(),
            "Sub-category": frame["sub_category"].tolist(),
            "Forecast month": frame["forecast_month"].astype(str).tolist(),
            "Predicted quantity": [float(value) for value in frame["predicted_quantity"]],
            "Horizon": [int(value) for value in frame["horizon"]],
            "Selected model": [MODEL_LABELS.get(str(value), str(value)) for value in frame["selected_model"]],
        }
    )


def _model_table(scores: tuple[object, ...]) -> pd.DataFrame:
    columns = [
        "Product ID",
        "Product name",
        "Model",
        "Selected",
        "Validation windows",
        "Mean WAPE",
        "Pooled WAPE",
        "MAE",
        "RMSE",
        "MAPE",
        "R²",
        "Note",
    ]
    records = []
    for item in scores:
        records.append(
            {
                "Product ID": item.product_id,
                "Product name": item.product_name,
                "Model": MODEL_LABELS.get(item.model, item.model),
                "Selected": "Yes" if item.selected else "No",
                "Validation windows": str(item.window_count) if item.eligible else _UNAVAILABLE,
                "Mean WAPE": format_metric(item.mean_wape, "rate"),
                "Pooled WAPE": format_metric(item.pooled_wape, "rate"),
                "MAE": format_metric(item.mae, "amount"),
                "RMSE": format_metric(item.rmse, "amount"),
                "MAPE": format_metric(item.mape, "rate"),
                "R²": format_metric(item.r2, "score"),
                "Note": item.exclusion_reason or "",
            }
        )
    return pd.DataFrame.from_records(records, columns=columns)


def _holdout_table(rows: tuple[object, ...]) -> pd.DataFrame:
    columns = ["Product ID", "Product name", "Model", "Holdout period", "MAE", "RMSE", "WAPE", "MAPE", "R²"]
    records = []
    for item in rows:
        start = item.periods[0] if item.periods else ""
        end = item.periods[-1] if item.periods else ""
        period = start if start == end else f"{start} to {end}"
        records.append(
            {
                "Product ID": item.product_id,
                "Product name": item.product_name,
                "Model": MODEL_LABELS.get(item.model, item.model),
                "Holdout period": period,
                "MAE": item.mae,
                "RMSE": item.rmse,
                "WAPE": item.wape,
                "MAPE": item.mape,
                "R²": item.r2,
            }
        )
    return pd.DataFrame.from_records(records, columns=columns)


def _conflict_table(
    result: ProductDemandForecast,
    keys: set[tuple[str | None, str | None]] | None = None,
) -> pd.DataFrame:
    ids = set() if keys is None else {product_id for product_id, _name in keys if product_id}
    names = set() if keys is None else {product_name for _product_id, product_name in keys if product_name}
    rows = result.identity_conflicts
    if keys is not None:
        rows = tuple(
            item
            for item in rows
            if (item.field == "product_id" and item.value in ids) or (item.field == "product_name" and item.value in names)
        )
    return pd.DataFrame(
        [
            {
                "Field": item.field,
                "Value": item.value,
                "Other field": item.other_field,
                "Other values": " | ".join(item.other_values),
            }
            for item in rows
        ],
        columns=["Field", "Value", "Other field", "Other values"],
    )


def _empty_focus() -> ProductFocus:
    eligibility = _eligibility_table(())
    forecasts = _forecast_table(pd.DataFrame())
    models = _model_table(())
    holdouts = _holdout_table(())
    conflicts = pd.DataFrame(columns=["Field", "Value", "Other field", "Other values"])
    return ProductFocus(
        matched=0,
        forecasted=0,
        product_id=None,
        product_name=None,
        category=None,
        sub_category=None,
        selected_model=None,
        selected_label=None,
        selection_reason=None,
        history_periods=(),
        history_quantity=(),
        future_periods=(),
        future_quantity=(),
        model_table=models,
        holdout_periods=(),
        holdout_mae=None,
        holdout_rmse=None,
        holdout_wape=None,
        holdout_mape=None,
        holdout_r2=None,
        forecast_table=forecasts,
        eligibility_table=eligibility,
        forecast_csv=forecasts.to_csv(index=False),
        eligibility_csv=eligibility.to_csv(index=False),
        conflict_csv=conflicts.to_csv(index=False),
        model_csv=models.to_csv(index=False),
        holdout_csv=holdouts.to_csv(index=False),
    )
