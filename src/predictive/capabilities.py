"""Detect which predictive tasks a canonical table can support.

A field counts only when it has at least one usable value. An all-missing
column does not make a task available. Availability does not mean the history
is long enough or that a later model will be accurate.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.predictive.types import PredictiveCapability

_LIMITATION = (
    "Availability does not mean the history is long enough or that a forecast will be accurate."
)


@dataclass(frozen=True)
class _Task:
    name: str
    title: str
    required: tuple[str, ...]
    any_of: tuple[str, ...]
    optional: tuple[str, ...]
    available_message: str
    purpose: str


_TASKS: tuple[_Task, ...] = (
    _Task(
        "sales_forecasting",
        "Sales forecasting",
        ("order_date", "sales"),
        (),
        (
            "quantity",
            "profit",
            "discount",
            "customer_id",
            "product_id",
            "product_name",
            "category",
            "sub_category",
            "region",
            "segment",
        ),
        "Sales forecasting can use order_date and sales.",
        "forecast sales",
    ),
    _Task(
        "product_demand_forecasting",
        "Product demand forecasting",
        ("order_date", "quantity"),
        ("product_id", "product_name"),
        ("product_id", "product_name", "category", "sub_category", "sales", "profit"),
        "Product demand forecasting can use order_date, quantity, and a product identifier.",
        "forecast product quantity",
    ),
    _Task(
        "customer_purchase_prediction",
        "Customer purchase prediction",
        ("customer_id", "order_date", "sales"),
        (),
        ("customer_name", "segment", "quantity", "profit", "category"),
        "Customer purchase prediction can use customer_id, order_date, and sales.",
        "predict a later purchase",
    ),
    _Task(
        "customer_value_analysis",
        "Customer value analysis",
        ("customer_id", "order_date", "sales"),
        (),
        ("profit", "quantity", "segment", "customer_name"),
        "Customer value analysis can use customer_id, order_date, and sales.",
        "analyse customer value",
    ),
    _Task(
        "profitability_prediction",
        "Profitability prediction",
        ("order_date", "sales", "profit"),
        (),
        ("cost", "discount", "quantity", "category", "sub_category"),
        "Profitability prediction can use order_date, sales, and profit.",
        "predict profit",
    ),
)

_DATE_FIELDS = {"order_date", "ship_date"}
_NUMBER_FIELDS = {"sales", "quantity", "discount", "profit", "cost"}


def detect_predictive_capabilities(frame: pd.DataFrame) -> tuple[PredictiveCapability, ...]:
    """Return one capability record for each predictive task.

    Args:
        frame: A canonical order-line table. The object is not modified.

    Returns:
        Capabilities in a stable order. A task is available only when every
        required field has a usable value.
    """
    if not isinstance(frame, pd.DataFrame):
        return tuple(_not_a_table(task) for task in _TASKS)
    return tuple(_assess(task, frame) for task in _TASKS)


def available_predictive_names(frame: pd.DataFrame) -> tuple[str, ...]:
    """Return the names of the predictive tasks that can be attempted."""
    return tuple(item.name for item in detect_predictive_capabilities(frame) if item.available)


def _assess(task: _Task, frame: pd.DataFrame) -> PredictiveCapability:
    missing: list[str] = []
    problems: list[str] = []
    for field in task.required:
        problem = _problem(frame, field)
        if problem is not None:
            missing.append(field)
            problems.append(problem)
    if task.any_of:
        usable = [field for field in task.any_of if _problem(frame, field) is None]
        if not usable:
            missing.extend(task.any_of)
            problems.append(_any_problem(frame, task.any_of))
    optional = tuple(
        field
        for field in task.optional
        if field not in task.required and _problem(frame, field) is None
    )
    if missing:
        message = f"{task.title} needs " + "; ".join(problems) + f". It cannot {task.purpose} yet."
        if task.name == "profitability_prediction" and "profit" in missing and _problem(frame, "cost") is None:
            message += " Cost is stored only and is not used as profit."
        return PredictiveCapability(task.name, False, tuple(missing), optional, message)
    message = f"{task.available_message} {_LIMITATION}"
    return PredictiveCapability(task.name, True, (), optional, message)


def _not_a_table(task: _Task) -> PredictiveCapability:
    required = task.required + task.any_of
    return PredictiveCapability(
        task.name,
        False,
        required,
        (),
        f"{task.title} expects a canonical table.",
    )


def _any_problem(frame: pd.DataFrame, fields: tuple[str, ...]) -> str:
    details = [_problem(frame, field) or field for field in fields]
    return "one of " + " or ".join(details)


def _problem(frame: pd.DataFrame, field: str) -> str | None:
    """Return why ``field`` cannot be used, or ``None`` when it has a usable value."""
    if field not in frame.columns:
        return f"{field} is not in the table"
    series = frame[field]
    if field in _DATE_FIELDS:
        if not pd.api.types.is_datetime64_any_dtype(series):
            return f"{field} is present but is not a datetime column"
        if not bool(series.notna().any()):
            return f"{field} is present but has no usable values"
        return None
    if field in _NUMBER_FIELDS:
        if pd.api.types.is_bool_dtype(series) or not pd.api.types.is_numeric_dtype(series):
            return f"{field} is present but is not a numeric measure"
        if not _has_finite(series):
            return f"{field} is present but has no usable values"
        return None
    if not _has_identifier(series):
        return f"{field} is present but has no usable values"
    return None


def _has_finite(series: pd.Series) -> bool:
    values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    return bool(np.isfinite(values).any())


def _has_identifier(series: pd.Series) -> bool:
    if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
        return _has_finite(series)
    if pd.api.types.is_datetime64_any_dtype(series):
        return bool(series.notna().any())
    text = series.astype("string").str.strip()
    return bool(((text.notna()) & (text != "")).any())
