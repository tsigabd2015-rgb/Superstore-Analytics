"""Shared dashboard widgets.

The public names below still import from this package. They load on first use
so that importing one widget does not import every sibling. ``charts`` imports
``ChartSeries`` from ``overview_data``, and ``overview_data`` imports an empty
selection note from this package. Loading ``charts`` from this file at import
time closes that cycle.
"""

from __future__ import annotations

import importlib
from typing import Any

__all__ = [
    "PUBLIC_NAVIGATION",
    "render_chart_slot",
    "render_data_table",
    "render_export_controls",
    "render_filter_bar",
    "render_heading",
    "render_kpis",
    "render_sidebar",
]

_EXPORTS: dict[str, tuple[str, str]] = {
    "PUBLIC_NAVIGATION": ("dashboard.components.sidebar", "PUBLIC_NAVIGATION"),
    "render_chart_slot": ("dashboard.components.charts", "render_chart_slot"),
    "render_data_table": ("dashboard.components.tables", "render_data_table"),
    "render_export_controls": ("dashboard.components.export", "render_export_controls"),
    "render_filter_bar": ("dashboard.components.filters", "render_filter_bar"),
    "render_heading": ("dashboard.components.header", "render_heading"),
    "render_kpis": ("dashboard.components.kpi", "render_kpis"),
    "render_sidebar": ("dashboard.components.sidebar", "render_sidebar"),
}


def __getattr__(name: str) -> Any:
    """Load one public widget the first time a caller asks for it."""
    try:
        module_name, attribute = _EXPORTS[name]
    except KeyError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
    value = getattr(importlib.import_module(module_name), attribute)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
