"""Prepare canonical lines for a later predictive task.

Preparation aggregates observed transactions. It does not fit a model, impute
from future rows, or invent periods unless the caller asks for that treatment.
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from src.predictive.exceptions import PredictiveDataError
from src.predictive.types import ProductDemandPreparation, SalesSeriesPreparation
from src.predictive.validation import checked_copy, identity_conflicts, inspect_predictive_frame

FREQUENCIES: tuple[str, ...] = ("day", "week", "month")
HOLDOUT_MIN_OBSERVED_PERIODS = 3
FORECAST_MIN_OBSERVED_PERIODS = 8

_FREQUENCY_CODE = {"day": "D", "week": "W-SUN", "month": "M"}


def prepare_sales_series(
    frame: pd.DataFrame,
    frequency: str,
    *,
    fill_missing: bool = False,
) -> SalesSeriesPreparation:
    """Aggregate sales by day, week, or month.

    Args:
        frame: Canonical order lines. The object is not modified.
        frequency: ``day``, ``week``, or ``month``. Weeks start on Monday and
            end on Sunday.
        fill_missing: When ``True``, periods inside the observed date range
            that have no transactions are added with sales of zero and
            ``observed`` set to ``False``. Those zeros are a requested
            treatment, not evidence of zero demand.

    Returns:
        The observed series, the undated sales kept beside it, and whether the
        history meets the package minimums. The minimums are not a promise of
        forecast accuracy.

    Raises:
        PredictiveDataError: The frequency is unknown, or ``order_date`` or
            ``sales`` is missing or has the wrong type.
    """
    code = _frequency_code(frequency)
    checked = checked_copy(frame)
    _require_columns(checked, ("order_date", "sales"))
    inspection = inspect_predictive_frame(checked)
    dated = checked.loc[checked["order_date"].notna()].copy()
    undated = checked.loc[checked["order_date"].isna()]
    observed_start, observed_end, full_labels, observed_labels = _period_index(dated, code)
    series = _aggregate_measure(dated, code, "sales")
    missing = tuple(label for label in full_labels if label not in observed_labels)
    if fill_missing:
        series = _fill_gaps(series, full_labels, measure="sales")
    holdout, ready, note = _history(len(observed_labels))
    if fill_missing:
        note = (
            f"{note} Filled periods use a requested zero. "
            "That zero is not evidence that demand was zero."
        )
    return SalesSeriesPreparation(
        frequency=frequency,
        series=series,
        observed_start=observed_start,
        observed_end=observed_end,
        observed_period_count=len(observed_labels),
        missing_period_count=len(missing),
        missing_periods=missing,
        fill_missing=fill_missing,
        undated_line_count=int(len(undated)),
        undated_sales=_finite_total(undated["sales"]) if len(undated) else None,
        negative_sales_count=0 if inspection.negative_sales_count is None else inspection.negative_sales_count,
        zero_sales_count=0 if inspection.zero_sales_count is None else inspection.zero_sales_count,
        missing_sales_count=0 if inspection.missing_sales_count is None else inspection.missing_sales_count,
        duplicate_row_count=inspection.duplicate_row_count,
        holdout_possible=holdout,
        ready_for_forecasting=ready,
        history_note=note,
    )


def prepare_product_demand(
    frame: pd.DataFrame,
    frequency: str,
    *,
    fill_missing: bool = False,
) -> ProductDemandPreparation:
    """Aggregate quantity by product identity and period.

    When both ``product_id`` and ``product_name`` are present, each distinct
    pair stays on its own rows. A shared id with two names is not collapsed
    into one product.

    Args:
        frame: Canonical order lines. The object is not modified.
        frequency: ``day``, ``week``, or ``month``.
        fill_missing: When ``True``, fill gaps between each product's own
            first and last observed period. Periods before the first observed
            sale for that product are not created.

    Returns:
        One series per product identity, with conflicting identities kept apart.

    Raises:
        PredictiveDataError: The frequency is unknown, or the table has no
            usable date, quantity, or product identifier.
    """
    code = _frequency_code(frequency)
    checked = checked_copy(frame)
    _require_columns(checked, ("order_date", "quantity"))
    identity_fields = tuple(field for field in ("product_id", "product_name") if field in checked.columns)
    if not identity_fields:
        raise PredictiveDataError(
            "Product demand preparation needs product_id or product_name.",
            code="missing_field",
        )
    conflicts = identity_conflicts(checked)
    dated = checked.loc[checked["order_date"].notna()].copy()
    undated = checked.loc[checked["order_date"].isna()]
    observed_start, observed_end, _full, observed_labels = _period_index(dated, code)
    series, missing_count = _aggregate_products(
        dated,
        code,
        identity_fields,
        fill_missing=fill_missing,
    )
    quantity = checked["quantity"]
    numeric = pd.to_numeric(quantity, errors="coerce")
    array = numeric.to_numpy(dtype=float)
    finite = np.isfinite(array)
    missing_quantity = int(quantity.isna().sum())
    negative_quantity = int((finite & (array < 0)).sum())
    holdout, ready, note = _history(len(observed_labels))
    if conflicts:
        note = f"{note} {len(conflicts)} product identity conflicts were kept as separate series."
    if fill_missing:
        note = (
            f"{note} Filled product periods use a requested zero between that product's "
            "own observed dates. That zero is not evidence of zero demand."
        )
    return ProductDemandPreparation(
        frequency=frequency,
        series=series,
        identity_fields=identity_fields,
        observed_start=observed_start,
        observed_end=observed_end,
        observed_period_count=len(observed_labels),
        missing_period_count=missing_count,
        fill_missing=fill_missing,
        undated_line_count=int(len(undated)),
        identity_conflicts=conflicts,
        missing_quantity_count=missing_quantity,
        negative_quantity_count=negative_quantity,
        holdout_possible=holdout,
        ready_for_forecasting=ready,
        history_note=note,
    )


def _frequency_code(frequency: str) -> str:
    code = _FREQUENCY_CODE.get(frequency)
    if code is None:
        raise PredictiveDataError(
            "Time aggregation accepts day, week, or month.",
            code="invalid_frequency",
        )
    return code


def _require_columns(frame: pd.DataFrame, columns: tuple[str, ...]) -> None:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise PredictiveDataError(
            f"Preparation needs {', '.join(missing)}.",
            code="missing_field",
        )


def _period_index(
    dated: pd.DataFrame,
    code: str,
) -> tuple[date | None, date | None, tuple[str, ...], set[str]]:
    if dated.empty:
        return None, None, (), set()
    start_stamp = dated["order_date"].min()
    end_stamp = dated["order_date"].max()
    full = pd.period_range(start_stamp.to_period(code), end_stamp.to_period(code), freq=code)
    full_labels = tuple(_period_label(period) for period in full)
    observed = {_period_label(period) for period in dated["order_date"].dt.to_period(code)}
    return start_stamp.date(), end_stamp.date(), full_labels, observed


def _aggregate_measure(dated: pd.DataFrame, code: str, measure: str) -> pd.DataFrame:
    if dated.empty:
        return pd.DataFrame(columns=["period", measure, "line_count", "observed"])
    work = dated.copy()
    work["period"] = _period_labels(work["order_date"], code)
    grouped = work.groupby("period", sort=True, dropna=False)
    summary = pd.DataFrame(
        {
            measure: grouped[measure].apply(_finite_total, include_groups=False),
            "line_count": grouped.size(),
        }
    )
    summary["observed"] = True
    return summary.reset_index()


def _aggregate_products(
    dated: pd.DataFrame,
    code: str,
    identity_fields: tuple[str, ...],
    *,
    fill_missing: bool,
) -> tuple[pd.DataFrame, int]:
    columns = ["period", *identity_fields, "quantity", "line_count", "observed"]
    if dated.empty:
        return pd.DataFrame(columns=columns), 0
    work = dated.copy()
    work["period"] = _period_labels(work["order_date"], code)
    keys = [*identity_fields, "period"]
    grouped = work.groupby(keys, sort=True, dropna=False)
    summary = grouped["quantity"].apply(_finite_total, include_groups=False).reset_index(name="quantity")
    counts = grouped.size().reset_index(name="line_count")
    summary = summary.merge(counts, on=keys, how="left")
    summary["observed"] = True
    pieces = [summary]
    missing_count = 0
    for values, product in summary.groupby(list(identity_fields), sort=False, dropna=False):
        filled, gaps = _product_gaps(values, product, identity_fields, code, fill_missing=fill_missing)
        missing_count += gaps
        if fill_missing and not filled.empty:
            pieces.append(filled)
    if fill_missing and len(pieces) > 1:
        summary = pd.concat(pieces, ignore_index=True)
    ordered = ["period", *identity_fields, "quantity", "line_count", "observed"]
    return summary.loc[:, ordered].sort_values(["period", *identity_fields], kind="mergesort").reset_index(drop=True), missing_count


def _product_gaps(
    values: object,
    product: pd.DataFrame,
    identity_fields: tuple[str, ...],
    code: str,
    *,
    fill_missing: bool,
) -> tuple[pd.DataFrame, int]:
    labels = sorted(set(str(label) for label in product["period"].tolist()))
    empty = pd.DataFrame(columns=["period", *identity_fields, "quantity", "line_count", "observed"])
    if len(labels) < 2:
        return empty, 0
    missing_labels = _missing_period_labels(labels, code)
    if not missing_labels or not fill_missing:
        return empty, len(missing_labels)
    identity = values if isinstance(values, tuple) else (values,)
    rows: list[dict[str, object]] = []
    for label in missing_labels:
        row: dict[str, object] = {"period": label, "quantity": 0.0, "line_count": 0, "observed": False}
        for field, value in zip(identity_fields, identity):
            row[field] = value
        rows.append(row)
    return pd.DataFrame(rows), len(rows)


def _missing_period_labels(labels: list[str], code: str) -> tuple[str, ...]:
    """Month labels between the first and last observed label that are absent."""
    if code == "M":
        return _missing_month_labels(labels)
    start = pd.Timestamp(labels[0]).to_period(code)
    end = pd.Timestamp(labels[-1]).to_period(code)
    observed = set(labels)
    return tuple(
        _period_label(period)
        for period in pd.period_range(start, end, freq=code)
        if _period_label(period) not in observed
    )


def _missing_month_labels(labels: list[str]) -> tuple[str, ...]:
    start = pd.Timestamp(labels[0])
    end = pd.Timestamp(labels[-1])
    observed = set(labels)
    missing: list[str] = []
    year, month = start.year, start.month
    while (year, month) <= (end.year, end.month):
        label = f"{year:04d}-{month:02d}-01"
        if label not in observed:
            missing.append(label)
        month += 1
        if month == 13:
            month = 1
            year += 1
    return tuple(missing)


def _period_labels(dates: pd.Series, code: str) -> pd.Series:
    """Period-start dates as ``YYYY-MM-DD``, one per order date."""
    stamps = dates.dt.to_period(code).dt.to_timestamp()
    return stamps.dt.strftime("%Y-%m-%d")


def _fill_gaps(series: pd.DataFrame, full_labels: tuple[str, ...], *, measure: str) -> pd.DataFrame:
    if not full_labels:
        return series
    observed = set(series["period"].astype(str)) if not series.empty else set()
    rows: list[dict[str, object]] = []
    for label in full_labels:
        if label in observed:
            continue
        rows.append({"period": label, measure: 0.0, "line_count": 0, "observed": False})
    if not rows:
        return series.reset_index(drop=True)
    combined = pd.concat([series, pd.DataFrame(rows)], ignore_index=True)
    return combined.sort_values("period", kind="mergesort").reset_index(drop=True)


def _period_label(period: pd.Period) -> str:
    return period.start_time.date().isoformat()


def _finite_total(values: pd.Series) -> float | None:
    array = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)
    finite = array[np.isfinite(array)]
    if finite.size == 0:
        return None
    return float(finite.sum())


def _history(observed_period_count: int) -> tuple[bool, bool, str]:
    if observed_period_count == 0:
        return (
            False,
            False,
            "No dated periods were observed. A forecast is not identified from an empty history. "
            "This check does not measure accuracy.",
        )
    if observed_period_count < HOLDOUT_MIN_OBSERVED_PERIODS:
        return (
            False,
            False,
            f"{observed_period_count} observed periods are too short for a chronological holdout. "
            f"A holdout needs at least {HOLDOUT_MIN_OBSERVED_PERIODS} periods. "
            "This check does not measure accuracy.",
        )
    if observed_period_count < FORECAST_MIN_OBSERVED_PERIODS:
        return (
            True,
            False,
            f"{observed_period_count} observed periods can support a short chronological holdout. "
            f"Fewer than {FORECAST_MIN_OBSERVED_PERIODS} periods is a short history for forecasting. "
            "This check does not guarantee accuracy.",
        )
    return (
        True,
        True,
        f"{observed_period_count} observed periods meet the minimum history used by this package. "
        "That minimum does not guarantee forecast accuracy.",
    )
