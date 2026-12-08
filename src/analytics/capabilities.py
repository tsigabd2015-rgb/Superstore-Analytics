"""Detect which retail analyses a canonical table can support.

Detection uses column names only. A missing optional column leaves that
analysis unavailable. Cost is never treated as a substitute for profit.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class _Requirement:
    """A group of fields that must all be present, or any one of them."""

    kind: str
    fields: tuple[str, ...]


@dataclass(frozen=True)
class Capability:
    """Whether one family of analytics can run on a table."""

    name: str
    available: bool
    present_fields: tuple[str, ...]
    missing_fields: tuple[str, ...]
    reason: str


_CAPABILITIES: tuple[tuple[str, str, tuple[_Requirement, ...]], ...] = (
    (
        "sales",
        "Sales analytics",
        (_Requirement("all", ("order_date", "sales")),),
    ),
    (
        "product",
        "Product analytics",
        (
            _Requirement("all", ("sales",)),
            _Requirement("any", ("product_id", "product_name", "category")),
        ),
    ),
    (
        "customer",
        "Customer analytics",
        (_Requirement("all", ("customer_id", "order_date", "sales")),),
    ),
    (
        "regional",
        "Regional analytics",
        (
            _Requirement("all", ("sales",)),
            _Requirement("any", ("country", "region", "state", "city")),
        ),
    ),
    (
        "discount",
        "Discount analytics",
        (_Requirement("all", ("discount", "sales")),),
    ),
    (
        "shipping",
        "Shipping analytics",
        (
            _Requirement("all", ("order_date",)),
            _Requirement("any", ("ship_date", "ship_mode")),
        ),
    ),
    (
        "profitability",
        "Profitability",
        (_Requirement("all", ("sales", "profit")),),
    ),
)


def detect_capabilities(frame: pd.DataFrame) -> tuple[Capability, ...]:
    """Return the analytics that the table's columns can support.

    Args:
        frame: A table. Only column names are inspected.

    Returns:
        One capability record for each supported analysis, in a stable order.
    """
    columns = {str(name) for name in frame.columns}
    return tuple(_capability(name, title, requirements, columns) for name, title, requirements in _CAPABILITIES)


def available_capability_names(frame: pd.DataFrame) -> tuple[str, ...]:
    """Return the names of the analyses that can run.

    Args:
        frame: A table. Only column names are inspected.

    Returns:
        Capability names whose required columns are present.
    """
    return tuple(item.name for item in detect_capabilities(frame) if item.available)


def _capability(
    name: str,
    title: str,
    requirements: tuple[_Requirement, ...],
    columns: set[str],
) -> Capability:
    present: list[str] = []
    missing: list[str] = []
    available = True
    for requirement in requirements:
        found = tuple(field for field in requirement.fields if field in columns)
        present.extend(found)
        if requirement.kind == "all":
            absent = tuple(field for field in requirement.fields if field not in columns)
            missing.extend(absent)
            if absent:
                available = False
        elif not found:
            available = False
            missing.append(" or ".join(requirement.fields))
    present_fields = tuple(dict.fromkeys(present))
    missing_fields = tuple(dict.fromkeys(missing))
    if available:
        reason = f"{title} can use {', '.join(present_fields)}."
    elif name == "profitability" and "cost" in columns and "profit" not in columns:
        reason = (
            "Profitability needs a profit column. "
            "Cost is stored only and is not used to calculate profit."
        )
    else:
        reason = f"{title} needs {_missing_text(requirements, columns)}."
    return Capability(name, available, present_fields, missing_fields, reason)


def _missing_text(requirements: tuple[_Requirement, ...], columns: set[str]) -> str:
    parts: list[str] = []
    for requirement in requirements:
        found = [field for field in requirement.fields if field in columns]
        if requirement.kind == "all":
            absent = [field for field in requirement.fields if field not in columns]
            if absent:
                parts.append(", ".join(absent))
        elif not found:
            parts.append("one of " + " or ".join(requirement.fields))
    return " and ".join(parts)
