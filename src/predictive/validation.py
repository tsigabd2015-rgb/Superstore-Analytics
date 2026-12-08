"""Inspect a canonical table before a predictive task.

The inspection copies nothing back onto the caller's frame. Negative sales,
negative profit, zeros, and missing values are counted and kept.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.analytics.input import AnalyticsDataError, validate_analytics_frame
from src.predictive.exceptions import PredictiveDataError
from src.predictive.types import IdentityConflict, PredictiveInspection


def inspect_predictive_frame(frame: pd.DataFrame) -> PredictiveInspection:
    """Describe predictive data issues without changing ``frame``.

    Args:
        frame: A canonical order-line table.

    Returns:
        Counts and messages. Rows are not dropped and missing values are not
        replaced with zero.

    Raises:
        PredictiveDataError: ``frame`` is not a dataframe, or a present
            canonical date or measure has the wrong type.
    """
    checked = checked_copy(frame)
    return _profile(checked)


def checked_copy(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a validated copy using the analytics type rules.

    Args:
        frame: A canonical table.

    Returns:
        A copy. The caller's object is not modified.

    Raises:
        PredictiveDataError: The table fails the shared analytics type checks.
    """
    try:
        return validate_analytics_frame(frame)
    except AnalyticsDataError as exc:
        raise PredictiveDataError(str(exc), code=exc.code) from exc


def identity_conflicts(frame: pd.DataFrame) -> tuple[IdentityConflict, ...]:
    """Return product ids and names that point at more than one partner value.

    Args:
        frame: A table that may contain ``product_id`` and ``product_name``.

    Returns:
        One conflict for each identifier value with several partner values.
        The rows themselves are not merged or removed.
    """
    if "product_id" not in frame.columns or "product_name" not in frame.columns:
        return ()
    conflicts: list[IdentityConflict] = []
    conflicts.extend(_conflicts(frame, "product_id", "product_name"))
    conflicts.extend(_conflicts(frame, "product_name", "product_id"))
    return tuple(conflicts)


def _profile(frame: pd.DataFrame) -> PredictiveInspection:
    sales = _measure_counts(frame, "sales")
    profit_negative = _negative_count(frame, "profit")
    undated = _undated_count(frame)
    inconsistent = _inconsistent_orders(frame)
    conflicts = identity_conflicts(frame)
    duplicate_count = int(frame.duplicated().sum())
    messages = _messages(
        row_count=len(frame),
        duplicate_count=duplicate_count,
        sales=sales,
        profit_negative=profit_negative,
        undated=undated,
        inconsistent=inconsistent,
        conflicts=conflicts,
    )
    return PredictiveInspection(
        row_count=len(frame),
        duplicate_row_count=duplicate_count,
        negative_sales_count=None if sales is None else sales[0],
        zero_sales_count=None if sales is None else sales[1],
        missing_sales_count=None if sales is None else sales[2],
        non_finite_sales_count=None if sales is None else sales[3],
        negative_profit_count=profit_negative,
        undated_count=undated,
        inconsistent_order_count=inconsistent,
        identity_conflicts=conflicts,
        messages=tuple(messages),
    )


def _measure_counts(frame: pd.DataFrame, column: str) -> tuple[int, int, int, int] | None:
    if column not in frame.columns:
        return None
    values = frame[column]
    missing = int(values.isna().sum())
    numeric = pd.to_numeric(values, errors="coerce")
    array = numeric.to_numpy(dtype=float)
    finite = np.isfinite(array)
    present = values.notna().to_numpy()
    non_finite = int((present & ~finite).sum())
    negative = int((finite & (array < 0)).sum())
    zero = int((finite & (array == 0)).sum())
    return negative, zero, missing, non_finite


def _negative_count(frame: pd.DataFrame, column: str) -> int | None:
    counts = _measure_counts(frame, column)
    if counts is None:
        return None
    return counts[0]


def _undated_count(frame: pd.DataFrame) -> int | None:
    if "order_date" not in frame.columns:
        return None
    return int(frame["order_date"].isna().sum())


def _inconsistent_orders(frame: pd.DataFrame) -> int | None:
    if "order_id" not in frame.columns or "order_date" not in frame.columns:
        return None
    located = frame.loc[frame["order_id"].notna() & frame["order_date"].notna(), ["order_id", "order_date"]]
    if located.empty:
        return 0
    distinct = located.groupby("order_id", sort=False)["order_date"].nunique(dropna=True)
    return int(distinct.gt(1).sum())


def _conflicts(frame: pd.DataFrame, field: str, other: str) -> list[IdentityConflict]:
    located = frame.loc[frame[field].notna() & frame[other].notna(), [field, other]]
    if located.empty:
        return []
    found: list[IdentityConflict] = []
    for value, group in located.groupby(field, sort=False):
        partners = tuple(dict.fromkeys(str(item) for item in group[other].tolist()))
        if len(partners) > 1:
            found.append(IdentityConflict(field, str(value), other, partners))
    return found


def _messages(
    *,
    row_count: int,
    duplicate_count: int,
    sales: tuple[int, int, int, int] | None,
    profit_negative: int | None,
    undated: int | None,
    inconsistent: int | None,
    conflicts: tuple[IdentityConflict, ...],
) -> list[str]:
    messages = [f"{row_count} rows were inspected. No rows were deleted."]
    if duplicate_count:
        messages.append(
            f"{duplicate_count} exact duplicate rows were counted and kept."
        )
    if sales is not None:
        negative, zero, missing, non_finite = sales
        if negative:
            messages.append(f"{negative} lines have negative sales. They were kept.")
        if zero:
            messages.append(f"{zero} lines have sales of zero. Zero is not treated as missing.")
        if missing:
            messages.append(f"{missing} lines have missing sales. Missing is not treated as zero.")
        if non_finite:
            messages.append(f"{non_finite} lines have non-finite sales. They were kept and are not usable measures.")
    if profit_negative:
        messages.append(f"{profit_negative} lines have negative profit. They were kept.")
    if undated:
        messages.append(f"{undated} lines have no order date. They are not placed in a forecast period.")
    if inconsistent:
        messages.append(f"{inconsistent} orders record more than one order date. Those lines were kept.")
    if conflicts:
        messages.append(
            f"{len(conflicts)} product identity conflicts were found. Conflicting ids and names are not merged."
        )
    return messages
