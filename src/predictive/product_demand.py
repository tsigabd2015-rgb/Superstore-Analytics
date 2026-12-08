"""Monthly quantity forecasts for individual products.

Each product is scored with the same expanding-window comparison used for
monthly sales. The final holdout is not used to choose the model. Conflicting
product identities are reported and are not combined into one series.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.predictive.evaluation import evaluate_regression
from src.predictive.exceptions import PredictiveDataError
from src.predictive.forecasting import DEFAULT_HORIZON, DEFAULT_SEASON, MAX_HORIZON, MIN_HORIZON
from src.predictive.forecasting_models import forecast_model
from src.predictive.forecasting_validation import PRIMARY_METRIC, compare_models, select_model, selection_windows
from src.predictive.preparation import _missing_month_labels, prepare_product_demand
from src.predictive.types import (
    ForecastConfiguration,
    IdentityConflict,
    ProductDemandForecast,
    ProductEligibility,
    ProductHoldoutResult,
    ProductModelScore,
    ProductSelection,
)
from src.predictive.validation import checked_copy, identity_conflicts

_FORECAST_COLUMNS = (
    "product_id",
    "product_name",
    "category",
    "sub_category",
    "forecast_month",
    "predicted_quantity",
    "horizon",
    "selected_model",
)
_HISTORY_COLUMNS = ("product_id", "product_name", "period", "quantity", "observed")


@dataclass(frozen=True)
class _Product:
    token: str
    product_id: str | None
    product_name: str | None
    category: str | None
    sub_category: str | None
    metadata_note: str | None
    undated_quantity: float | None
    lines: pd.DataFrame


def forecast_product_demand(
    frame: pd.DataFrame,
    *,
    horizon: int = DEFAULT_HORIZON,
    season_length: int = DEFAULT_SEASON,
    holdout_size: int | None = None,
    min_train: int | None = None,
    fill_missing: bool = False,
    product_ids: tuple[str, ...] | list[str] | None = None,
    product_names: tuple[str, ...] | list[str] | None = None,
    budget: object | None = None,
) -> ProductDemandForecast:
    """Forecast monthly quantity for each product with enough safe history.

    Args:
        frame: Canonical order lines. The object is not modified.
        horizon: Future months, from 1 to 12. Every product uses this horizon.
        season_length: Months in one seasonal cycle. The default is 12.
        holdout_size: Latest months reserved from model selection. The default
            is ``horizon``. It must be at least ``horizon``.
        min_train: Smallest expanding training prefix. The default is the
            seasonal length. A product must also have enough observed months
            for this prefix and the holdout. Meeting that count does not
            guarantee forecast quality.
        fill_missing: When ``True``, months inside a product's own observed
            span with no transactions are filled with zero and marked
            unobserved. Those zeros are not evidence of zero demand.
        product_ids: When set, only these product ids are assessed.
        product_names: When set, only these product names are assessed. Both
            filters apply together.

    Returns:
        Eligibility, identity conflicts, model scores, one final holdout per
        forecast product, and future quantities. Products that cannot be
        forecast stay in the eligibility report.

    Raises:
        PredictiveDataError: The horizon or season is invalid, or the table
            has no usable date, quantity, or product identifier.
    """
    reserved, shortest = _settings(horizon, season_length, holdout_size, min_train)
    selected_ids = _filter_values(product_ids, "product_ids")
    selected_names = _filter_values(product_names, "product_names")
    configuration = ForecastConfiguration(
        horizon=horizon,
        season_length=season_length,
        holdout_size=reserved,
        min_train=shortest,
        fill_missing=fill_missing,
        non_negative=False,
        primary_metric=PRIMARY_METRIC,
    )
    checked = checked_copy(frame)
    _require_demand_columns(checked)
    filtered = _filter_products(checked, selected_ids, selected_names)
    for column in ("product_id", "product_name", "category", "sub_category"):
        if column in filtered.columns:
            filtered[column] = _clean(filtered[column])
    conflicts = identity_conflicts(filtered)
    products, excluded, conflict_rows = _assign_products(filtered, conflicts)
    history, forecasts, scores, selections, holdouts, eligibility = _forecast_products(
        products,
        conflict_rows,
        horizon=horizon,
        season_length=season_length,
        holdout_size=reserved,
        min_train=shortest,
        fill_missing=fill_missing,
        budget=budget,
    )
    predicted = None if forecasts.empty else float(forecasts["predicted_quantity"].sum())
    warnings = _warnings(filtered, conflicts, excluded, fill_missing, len(selections))
    return ProductDemandForecast(
        status="forecast" if selections else "insufficient_history",
        configuration=configuration,
        forecasts=forecasts,
        history=history,
        model_scores=tuple(scores),
        selections=tuple(selections),
        holdouts=tuple(holdouts),
        eligibility=tuple(eligibility),
        identity_conflicts=conflicts,
        excluded_line_count=excluded,
        undated_quantity=_undated_quantity(filtered),
        forecast_product_count=len(selections),
        predicted_quantity_total=predicted,
        warnings=warnings,
    )


def _settings(
    horizon: int,
    season_length: int,
    holdout_size: int | None,
    min_train: int | None,
) -> tuple[int, int]:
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
    reserved = horizon if holdout_size is None else holdout_size
    if reserved < horizon:
        raise PredictiveDataError(
            "The final holdout must cover the forecast horizon.",
            code="invalid_horizon",
        )
    return reserved, season_length if min_train is None else min_train


def _filter_values(values: tuple[str, ...] | list[str] | None, label: str) -> frozenset[str] | None:
    if values is None:
        return None
    if isinstance(values, (str, bytes)) or not isinstance(values, (list, tuple)):
        raise PredictiveDataError(
            f"{label} must be a list of product identifiers.",
            code="invalid_horizon",
        )
    return frozenset(str(value) for value in values)


def _require_demand_columns(frame: pd.DataFrame) -> None:
    missing = [column for column in ("order_date", "quantity") if column not in frame.columns]
    if missing:
        raise PredictiveDataError(
            f"Product demand forecasting needs {', '.join(missing)}.",
            code="missing_field",
        )
    if "product_id" not in frame.columns and "product_name" not in frame.columns:
        raise PredictiveDataError(
            "Product demand forecasting needs product_id or product_name.",
            code="missing_field",
        )


def _filter_products(
    frame: pd.DataFrame,
    product_ids: frozenset[str] | None,
    product_names: frozenset[str] | None,
) -> pd.DataFrame:
    selected = frame
    if product_ids is not None:
        if "product_id" not in selected.columns:
            return selected.iloc[0:0].copy()
        selected = selected.loc[_clean(selected["product_id"]).isin(product_ids)]
    if product_names is not None:
        if "product_name" not in selected.columns:
            return selected.iloc[0:0].copy()
        selected = selected.loc[_clean(selected["product_name"]).isin(product_names)]
    return selected.copy()


def _assign_products(
    frame: pd.DataFrame,
    conflicts: tuple[IdentityConflict, ...],
) -> tuple[tuple[_Product, ...], int, pd.DataFrame]:
    """Return safe products, the count of excluded lines, and conflict lines.

    A product id with more than one name is not forecast. Lines with no
    product id are kept only when the product name identifies one safe
    product, or when the name never appears with an id. Blank identities are
    not collected into one product.
    """
    ids = _clean(frame["product_id"]) if "product_id" in frame.columns else None
    names = _clean(frame["product_name"]) if "product_name" in frame.columns else None
    conflict_ids = {item.value for item in conflicts if item.field == "product_id"}
    names_with_several_ids = {item.value for item in conflicts if item.field == "product_name"}
    name_to_ids: dict[str, set[str]] = {}
    if ids is not None and names is not None:
        paired = pd.DataFrame({"product_id": ids, "product_name": names}).dropna()
        for product_id, product_name in paired.itertuples(index=False):
            name_to_ids.setdefault(str(product_name), set()).add(str(product_id))
    tokens: list[str | None] = []
    excluded = 0
    conflict_mask = []
    for position in range(len(frame)):
        product_id = None if ids is None else _at(ids, position)
        product_name = None if names is None else _at(names, position)
        if product_id is not None and product_id in conflict_ids:
            tokens.append(None)
            conflict_mask.append(True)
            excluded += 1
            continue
        conflict_mask.append(False)
        if product_id is not None:
            tokens.append(f"id:{product_id}")
            continue
        if product_name is None or product_name in names_with_several_ids:
            tokens.append(None)
            excluded += 1
            continue
        known = {value for value in name_to_ids.get(product_name, set()) if value not in conflict_ids}
        if len(known) > 1:
            tokens.append(None)
            excluded += 1
            continue
        if len(known) == 1:
            tokens.append(f"id:{next(iter(known))}")
            continue
        tokens.append(f"name:{product_name}")
    assigned = frame.copy()
    for column in ("product_name", "category", "sub_category"):
        if column in assigned.columns:
            assigned[column] = _clean(assigned[column])
    assigned["_token"] = tokens
    safe = assigned.loc[assigned["_token"].notna()].copy()
    conflict_lines = assigned.loc[conflict_mask].copy()
    products = tuple(_describe_product(token, group) for token, group in safe.groupby("_token", sort=True))
    return products, excluded, conflict_lines


def _describe_product(token: str, group: pd.DataFrame) -> _Product:
    product_id = None if token.startswith("name:") else token.removeprefix("id:")
    product_name, name_note = _consistent(group, "product_name")
    if product_id is None:
        product_name = token.removeprefix("name:")
        name_note = None
    category, category_note = _consistent(group, "category")
    sub_category, sub_note = _consistent(group, "sub_category")
    notes = tuple(note for note in (name_note, category_note, sub_note) if note)
    undated = group.loc[group["order_date"].isna()]
    dated = group.loc[group["order_date"].notna(), ["order_date", "quantity"]].copy()
    dated.insert(0, "product_id", str(token))
    return _Product(
        token=str(token),
        product_id=product_id,
        product_name=product_name,
        category=category,
        sub_category=sub_category,
        metadata_note=" ".join(notes) or None,
        undated_quantity=_finite_sum(undated["quantity"]) if len(undated) else None,
        lines=dated,
    )


def _forecast_products(
    products: tuple[_Product, ...],
    conflict_lines: pd.DataFrame,
    *,
    horizon: int,
    season_length: int,
    holdout_size: int,
    min_train: int,
    fill_missing: bool,
    budget: object | None = None,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    list[ProductModelScore],
    list[ProductSelection],
    list[ProductHoldoutResult],
    list[ProductEligibility],
]:
    history_rows: list[pd.DataFrame] = []
    forecast_rows: list[dict[str, object]] = []
    scores: list[ProductModelScore] = []
    selections: list[ProductSelection] = []
    holdouts: list[ProductHoldoutResult] = []
    eligibility: list[ProductEligibility] = []
    seen: set[str] = set()
    if products:
        prepared = _prepared_series(products, fill_missing=fill_missing)
        by_token = {product.token: product for product in products}
        if not prepared.empty:
            assessed = 0
            limit = None if budget is None else getattr(budget, "max_products", None)
            for token, series in prepared.groupby("product_id", sort=True):
                seen.add(str(token))
                product = by_token[str(token)]
                if limit is not None and assessed >= limit:
                    eligibility.append(
                        _eligibility(
                            product,
                            observed_months=0,
                            first_month=None,
                            last_month=None,
                            total=None,
                            missing=(),
                            negative=0,
                            eligible=False,
                            code="skipped_budget",
                            reason=(
                                "Skipped because the training budget limits how many products are evaluated. "
                                "This product was not scored and was not merged with another product."
                            ),
                        )
                    )
                    continue
                assessed += 1
                decision = _assess_series(
                    product,
                    series,
                    horizon=horizon,
                    season_length=season_length,
                    holdout_size=holdout_size,
                    min_train=min_train,
                    fill_missing=fill_missing,
                    budget=budget,
                )
                eligibility.append(decision.eligibility)
                if decision.history is not None:
                    history_rows.append(decision.history)
                scores.extend(decision.scores)
                if decision.selection is not None and decision.holdout is not None and decision.future:
                    selections.append(decision.selection)
                    holdouts.append(decision.holdout)
                    forecast_rows.extend(decision.future)
        for product in products:
            if product.token in seen:
                continue
            eligibility.append(
                _eligibility(
                    product,
                    observed_months=0,
                    first_month=None,
                    last_month=None,
                    total=None,
                    missing=(),
                    negative=0,
                    eligible=False,
                    code="no_history",
                    reason="The product has no dated quantity, so no model was scored.",
                )
            )
    eligibility.extend(_conflict_eligibility(conflict_lines))
    eligibility.sort(key=lambda item: (item.product_id or "", item.product_name or ""))
    history = pd.concat(history_rows, ignore_index=True) if history_rows else pd.DataFrame(columns=list(_HISTORY_COLUMNS))
    forecasts = pd.DataFrame(forecast_rows, columns=list(_FORECAST_COLUMNS))
    return history, forecasts, scores, selections, holdouts, eligibility


def _prepared_series(products: tuple[_Product, ...], *, fill_missing: bool) -> pd.DataFrame:
    pieces = [product.lines for product in products if not product.lines.empty]
    if not pieces:
        return pd.DataFrame(columns=["product_id", "period", "quantity", "line_count", "observed"])
    prepared = prepare_product_demand(pd.concat(pieces, ignore_index=True), "month", fill_missing=fill_missing)
    return prepared.series


@dataclass
class _Decision:
    eligibility: ProductEligibility
    history: pd.DataFrame | None
    scores: tuple[ProductModelScore, ...]
    selection: ProductSelection | None
    holdout: ProductHoldoutResult | None
    future: tuple[dict[str, object], ...]


def _assess_series(
    product: _Product,
    series: pd.DataFrame,
    *,
    horizon: int,
    season_length: int,
    holdout_size: int,
    min_train: int,
    fill_missing: bool,
    budget: object | None = None,
) -> _Decision:
    ordered = series.sort_values("period", kind="mergesort").reset_index(drop=True)
    observed = ordered.loc[ordered["observed"].astype(bool) & ordered["quantity"].notna()]
    periods = tuple(str(value) for value in observed["period"].tolist())
    missing = _missing_months(periods)
    negative = int((observed["quantity"].astype(float) < 0).sum()) if not observed.empty else 0
    total = _finite_sum(observed["quantity"]) if not observed.empty else None
    history = _history_frame(product, ordered)
    if observed.empty or total is None:
        return _stop(
            product,
            observed_months=0,
            first_month=None,
            last_month=None,
            total=None,
            missing=(),
            negative=0,
            code="no_history",
            reason="The product has no dated quantity, so no model was scored.",
            history=None,
        )
    first_month, last_month = periods[0], periods[-1]
    if missing and (not fill_missing or len(missing) > len(periods)):
        fill_note = (
            "Pass fill_missing=True to insert zeros for those months. "
            "An inserted zero is not an observed sale."
        )
        if len(missing) > len(periods):
            fill_note = (
                f"{len(missing)} missing months is more than the {len(periods)} observed months. "
                "That is too many gaps to treat as a continuous demand series. "
                "A filled zero would not be evidence of zero demand."
            )
        return _stop(
            product,
            observed_months=len(periods),
            first_month=first_month,
            last_month=last_month,
            total=total,
            missing=missing,
            negative=negative,
            code="missing_periods",
            reason=(
                f"{len(missing)} months between the first and last observed month have no quantity. "
                f"{fill_note}"
            ),
            history=history,
        )
    values = ordered["quantity"].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        return _stop(
            product,
            observed_months=len(periods),
            first_month=first_month,
            last_month=last_month,
            total=total,
            missing=missing,
            negative=negative,
            code="no_history",
            reason="The monthly quantity series has a non-finite total, so no model was scored.",
            history=history,
        )
    if len(periods) < min_train + holdout_size:
        return _stop(
            product,
            observed_months=len(periods),
            first_month=first_month,
            last_month=last_month,
            total=total,
            missing=missing,
            negative=negative,
            code="insufficient_history",
            reason=(
                f"{len(periods)} observed months are too short for a training length of {min_train} "
                f"and a final holdout of {holdout_size}. No model was selected. "
                "Meeting a longer minimum would not by itself guarantee forecast quality."
            ),
            history=history,
        )
    labels = ordered["period"].astype(str).reset_index(drop=True)
    prefix = len(values) - holdout_size
    windows = selection_windows(prefix, min_train=min_train, horizon=horizon)
    if not windows:
        return _stop(
            product,
            observed_months=len(periods),
            first_month=first_month,
            last_month=last_month,
            total=total,
            missing=missing,
            negative=negative,
            code="insufficient_history",
            reason="The history before the final holdout cannot form an expanding validation window. No model was selected.",
            history=history,
        )
    comparison, _window_scores = compare_models(
        values[:prefix],
        labels.iloc[:prefix],
        windows,
        season_length=season_length,
        non_negative=False,
        budget=budget,  # type: ignore[arg-type]
    )
    selected, reason = select_model(comparison)
    model_scores = tuple(_score_row(product, row, selected) for row in comparison)
    if selected is None:
        return _Decision(
            eligibility=_eligibility(
                product,
                observed_months=len(periods),
                first_month=first_month,
                last_month=last_month,
                total=total,
                missing=missing,
                negative=negative,
                eligible=False,
                code="insufficient_history",
                reason=reason,
            ),
            history=history,
            scores=model_scores,
            selection=None,
            holdout=None,
            future=(),
        )
    holdout_labels = labels.iloc[prefix : prefix + horizon]
    holdout_actual = values[prefix : prefix + horizon]
    configurations = 2 if budget is None else int(getattr(budget, "max_hyperparameter_configurations", 2))
    holdout_predicted = forecast_model(
        selected,
        values[:prefix],
        labels.iloc[:prefix],
        holdout_labels,
        season_length=season_length,
        non_negative=False,
        max_configurations=configurations,
    )
    metrics = evaluate_regression(holdout_actual, holdout_predicted)
    naive_wape = _reference_wape(
        "naive",
        comparison,
        values[:prefix],
        labels.iloc[:prefix],
        holdout_labels,
        holdout_actual,
        season_length=season_length,
    )
    seasonal_wape = _reference_wape(
        "seasonal_naive",
        comparison,
        values[:prefix],
        labels.iloc[:prefix],
        holdout_labels,
        holdout_actual,
        season_length=season_length,
    )
    future_labels = _future_labels(str(labels.iloc[-1]), horizon)
    future_predicted = forecast_model(
        selected,
        values,
        labels,
        pd.Series(future_labels),
        season_length=season_length,
        non_negative=False,
        tune_history=values[:prefix],
        max_configurations=configurations,
    )
    future = tuple(
        {
            "product_id": product.product_id,
            "product_name": product.product_name,
            "category": product.category,
            "sub_category": product.sub_category,
            "forecast_month": label,
            "predicted_quantity": float(value),
            "horizon": step,
            "selected_model": selected,
        }
        for step, (label, value) in enumerate(zip(future_labels, future_predicted, strict=True), start=1)
    )
    return _Decision(
        eligibility=_eligibility(
            product,
            observed_months=len(periods),
            first_month=first_month,
            last_month=last_month,
            total=total,
            missing=missing,
            negative=negative,
            eligible=True,
            code="eligible",
            reason=None,
        ),
        history=history,
        scores=model_scores,
        selection=ProductSelection(product.product_id, product.product_name, selected, reason),
        holdout=ProductHoldoutResult(
            product_id=product.product_id,
            product_name=product.product_name,
            model=selected,
            periods=tuple(str(label) for label in holdout_labels.tolist()),
            mae=metrics.mae.value,
            rmse=metrics.rmse.value,
            wape=metrics.wape.value,
            mape=metrics.mape.value,
            r2=metrics.r2.value,
            naive_wape=naive_wape,
            seasonal_naive_wape=seasonal_wape,
        ),
        future=future,
    )


def _reference_wape(
    model: str,
    comparison: tuple[object, ...],
    history: np.ndarray,
    history_periods: pd.Series,
    holdout_periods: pd.Series,
    holdout_actual: np.ndarray,
    *,
    season_length: int,
) -> float | None:
    """Score one simple baseline on the product holdout. Selection does not use the score."""
    if not any(getattr(item, "model", None) == model and getattr(item, "eligible", False) for item in comparison):
        return None
    predicted = forecast_model(
        model,
        history,
        history_periods,
        holdout_periods,
        season_length=season_length,
        non_negative=False,
    )
    return evaluate_regression(holdout_actual, predicted).wape.value


def _stop(
    product: _Product,
    *,
    observed_months: int,
    first_month: str | None,
    last_month: str | None,
    total: float | None,
    missing: tuple[str, ...],
    negative: int,
    code: str,
    reason: str,
    history: pd.DataFrame | None,
) -> _Decision:
    return _Decision(
        eligibility=_eligibility(
            product,
            observed_months=observed_months,
            first_month=first_month,
            last_month=last_month,
            total=total,
            missing=missing,
            negative=negative,
            eligible=False,
            code=code,
            reason=reason,
        ),
        history=history,
        scores=(),
        selection=None,
        holdout=None,
        future=(),
    )


def _eligibility(
    product: _Product,
    *,
    observed_months: int,
    first_month: str | None,
    last_month: str | None,
    total: float | None,
    missing: tuple[str, ...],
    negative: int,
    eligible: bool,
    code: str,
    reason: str | None,
) -> ProductEligibility:
    return ProductEligibility(
        product_id=product.product_id,
        product_name=product.product_name,
        category=product.category,
        sub_category=product.sub_category,
        observed_months=observed_months,
        first_month=first_month,
        last_month=last_month,
        total_quantity=total,
        missing_periods=missing,
        negative_quantity_periods=negative,
        undated_quantity=product.undated_quantity,
        eligible=eligible,
        reason_code=code,
        reason=reason,
        metadata_note=product.metadata_note,
    )


def _conflict_eligibility(lines: pd.DataFrame) -> list[ProductEligibility]:
    if lines.empty or "product_id" not in lines.columns:
        return []
    rows: list[ProductEligibility] = []
    cleaned = lines.copy()
    cleaned["_id"] = _clean(cleaned["product_id"])
    for product_id, group in cleaned.groupby("_id", sort=True, dropna=True):
        names = sorted({value for value in _clean(group["product_name"]).dropna().tolist()}) if "product_name" in group else []
        dated = group.loc[group["order_date"].notna()]
        months = sorted(
            {
                period.start_time.date().isoformat()
                for period in dated["order_date"].dt.to_period("M")
            }
        ) if not dated.empty else []
        category, category_note = _consistent(group, "category")
        sub_category, sub_note = _consistent(group, "sub_category")
        listed = ", ".join(names) if names else "more than one name"
        note = " ".join(item for item in (category_note, sub_note) if item) or None
        rows.append(
            ProductEligibility(
                product_id=str(product_id),
                product_name=None,
                category=category,
                sub_category=sub_category,
                observed_months=len(months),
                first_month=months[0] if months else None,
                last_month=months[-1] if months else None,
                total_quantity=_finite_sum(group["quantity"]),
                missing_periods=(),
                negative_quantity_periods=_negative_periods(group),
                undated_quantity=_finite_sum(group.loc[group["order_date"].isna(), "quantity"])
                if group["order_date"].isna().any()
                else None,
                eligible=False,
                reason_code="identity_conflict",
                reason=(
                    f"Product id {product_id} is recorded with {listed}. "
                    "Those names were not merged into one demand series."
                ),
                metadata_note=note,
            )
        )
    return rows


def _history_frame(product: _Product, ordered: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "product_id": product.product_id,
            "product_name": product.product_name,
            "period": ordered["period"].astype(str).tolist(),
            "quantity": [float(value) if pd.notna(value) else np.nan for value in ordered["quantity"].tolist()],
            "observed": [bool(value) for value in ordered["observed"].tolist()],
        }
    )


def _score_row(product: _Product, row: object, selected: str | None) -> ProductModelScore:
    metrics = row.metrics
    return ProductModelScore(
        product_id=product.product_id,
        product_name=product.product_name,
        model=row.model,
        eligible=row.eligible,
        selected=row.model == selected,
        window_count=row.window_count,
        mean_wape=row.mean_wape,
        pooled_wape=None if metrics is None else metrics.wape.value,
        mae=None if metrics is None else metrics.mae.value,
        rmse=None if metrics is None else metrics.rmse.value,
        mape=None if metrics is None else metrics.mape.value,
        r2=None if metrics is None else metrics.r2.value,
        exclusion_reason=row.exclusion_reason,
    )


def _warnings(
    frame: pd.DataFrame,
    conflicts: tuple[IdentityConflict, ...],
    excluded: int,
    fill_missing: bool,
    forecast_count: int,
) -> tuple[str, ...]:
    notes = [
        "A minimum history does not guarantee that a product forecast will be accurate.",
        "No transaction in a month is not evidence of zero demand. Stockouts are not recorded.",
        "Prediction intervals are not part of this forecast.",
        "A selected model is preferred only for that product, horizon, and validation setup.",
    ]
    undated = int(frame["order_date"].isna().sum()) if "order_date" in frame.columns else 0
    if undated:
        notes.append(f"{undated} undated lines stayed out of the monthly product series.")
    if conflicts:
        notes.append(
            f"{len(conflicts)} product identity conflicts were reported and were not merged into a forecast."
        )
    if excluded:
        notes.append(
            f"{excluded} lines were left out of product grouping because the product identity was missing or conflicting."
        )
    if fill_missing:
        notes.append("Filled months use a requested zero and are marked unobserved.")
    if forecast_count == 0:
        notes.append("No product had enough safe history for a selected model.")
    return tuple(notes)


def _missing_months(periods: tuple[str, ...]) -> tuple[str, ...]:
    if len(periods) < 2:
        return ()
    return _missing_month_labels(sorted(set(periods)))


def _future_labels(last_period: str, horizon: int) -> list[str]:
    last = pd.Timestamp(last_period)
    return [(last + pd.DateOffset(months=step)).strftime("%Y-%m-%d") for step in range(1, horizon + 1)]


def _consistent(frame: pd.DataFrame, column: str) -> tuple[str | None, str | None]:
    if column not in frame.columns:
        return None, None
    values = frame[column].dropna()
    unique = list(dict.fromkeys(str(value) for value in values.tolist() if str(value).strip()))
    if not unique:
        return None, None
    if len(unique) == 1:
        return unique[0], None
    label = "product name" if column == "product_name" else column.replace("_", " ")
    return None, f"The {label} is not consistent across the product's lines."


def _clean(series: pd.Series) -> pd.Series:
    text = series.astype("string").str.strip()
    return text.mask(text.isna() | text.eq(""))


def _at(series: pd.Series, position: int) -> str | None:
    value = series.iloc[position]
    if pd.isna(value):
        return None
    return str(value)


def _finite_sum(values: pd.Series) -> float | None:
    array = _finite_array(values)
    if array.size == 0:
        return None
    return float(array.sum())


def _finite_array(values: pd.Series) -> np.ndarray:
    numeric = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)
    return numeric[np.isfinite(numeric)]


def _undated_quantity(frame: pd.DataFrame) -> float | None:
    if frame.empty or "quantity" not in frame.columns:
        return None
    undated = frame.loc[frame["order_date"].isna(), "quantity"]
    if undated.empty:
        return None
    return _finite_sum(undated)


def _negative_periods(group: pd.DataFrame) -> int:
    dated = group.loc[group["order_date"].notna()]
    if dated.empty:
        return 0
    periods: set[str] = set()
    quantities = pd.to_numeric(dated["quantity"], errors="coerce").to_numpy(dtype=float)
    months = dated["order_date"].dt.to_period("M")
    for period, quantity in zip(months, quantities, strict=True):
        if np.isfinite(quantity) and quantity < 0:
            periods.add(period.start_time.date().isoformat())
    return len(periods)
