"""Import order for the public dashboard, and the chart component API."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from dashboard.components import charts
from dashboard.components.charts import render_chart_slot, render_series_chart
from dashboard.overview_data import ChartSeries

ROOT = Path(__file__).resolve().parents[1]


def _fresh(code: str) -> subprocess.CompletedProcess[str]:
    """Run one import in a process that has not loaded the dashboard."""
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )


def test_overview_data_imports_before_other_dashboard_modules() -> None:
    result = _fresh(
        "import dashboard.overview_data\n"
        "from dashboard.overview_data import ChartSeries, slice_by_order_date\n"
        "assert ChartSeries.__name__ == 'ChartSeries'\n"
        "assert callable(slice_by_order_date)\n"
    )
    assert result.returncode == 0, result.stderr


def test_pages_import_in_a_fresh_process() -> None:
    result = _fresh(
        "from dashboard.pages import PUBLIC_PAGES\n"
        "assert tuple(PUBLIC_PAGES) == (\n"
        "    'Overview', 'Sales', 'Products', 'Customers', 'Regions', 'Discounts', 'Shipping'\n"
        ")\n"
    )
    assert result.returncode == 0, result.stderr


def test_app_imports_without_starting() -> None:
    result = _fresh(
        "import dashboard.app\n"
        "assert callable(dashboard.app.main)\n"
    )
    assert result.returncode == 0, result.stderr


def test_public_component_imports_match_the_widget_modules() -> None:
    import dashboard.components as components
    from dashboard.components.export import render_export_controls
    from dashboard.components.filters import render_filter_bar
    from dashboard.components.header import render_heading
    from dashboard.components.kpi import render_kpis
    from dashboard.components.sidebar import PUBLIC_NAVIGATION, render_sidebar
    from dashboard.components.tables import render_data_table

    assert components.render_chart_slot is render_chart_slot
    assert components.render_data_table is render_data_table
    assert components.render_export_controls is render_export_controls
    assert components.render_filter_bar is render_filter_bar
    assert components.render_heading is render_heading
    assert components.render_kpis is render_kpis
    assert components.render_sidebar is render_sidebar
    assert components.PUBLIC_NAVIGATION == PUBLIC_NAVIGATION
    assert components.__all__ == [
        "PUBLIC_NAVIGATION",
        "render_chart_slot",
        "render_data_table",
        "render_export_controls",
        "render_filter_bar",
        "render_heading",
        "render_kpis",
        "render_sidebar",
    ]


def test_series_charts_keep_line_column_bar_and_grouped_traces() -> None:
    line = charts._figure(_series(kind="line"))
    column = charts._figure(_series(kind="column"))
    bar = charts._figure(_series(kind="bar", y=(3.0, 4.0)))
    grouped = charts._figure(
        _series(y_secondary=(5.0, -1.0), secondary_name="Profit")
    )

    assert line.data[0].type == "scatter"
    assert list(line.data[0].y) == [1.0, 2.0]
    assert column.data[0].type == "bar"
    assert column.data[0].orientation is None
    assert bar.data[0].orientation == "h"
    assert list(bar.data[0].y) == ["Jan", "Feb"]
    assert [trace.name for trace in grouped.data] == ["Sales", "Profit"]
    assert grouped.layout.barmode == "group"
    assert render_series_chart.__name__ == "render_series_chart"


def _series(**overrides: object) -> ChartSeries:
    values: dict[str, object] = {
        "title": "Sales",
        "kind": "line",
        "x": ("Jan", "Feb"),
        "y": (1.0, 2.0),
        "x_title": "Month",
        "y_title": "Sales",
        "color": "#1F6FEB",
        "hover": ("a", "b"),
    }
    values.update(overrides)
    return ChartSeries(**values)  # type: ignore[arg-type]
