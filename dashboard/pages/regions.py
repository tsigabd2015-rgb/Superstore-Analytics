"""Regional analytics."""

from __future__ import annotations

from datetime import date

import pandas as pd
import streamlit as st

from dashboard.components.charts import render_series_chart
from dashboard.components.empty_selection import render_empty_date_notice
from dashboard.components.export import render_csv_downloads
from dashboard.components.filters import render_order_date_filter, restore_widget, retain_widget
from dashboard.components.header import render_heading
from dashboard.components.insight import render_page_reading
from dashboard.components.kpi import render_kpi_cards
from dashboard.components.tables import render_data_table
from dashboard.overview_data import OverviewRangeError, order_date_bounds
from dashboard.page_support import render_as_standalone
from dashboard.region_data import (
    DEFAULT_LIMIT,
    country_filter_options,
    load_regions,
    region_filter_options,
    supported_levels,
)
from dashboard.state import capability_for, get_active_dataset, get_analytics_cache
from src.analytics.explanations import DEFAULT_THRESHOLDS


def render() -> None:
    """Render geographic performance for the active dataset."""
    render_heading(
        "Analytics",
        "Regional Analytics",
        "Recorded country, region, state, and city performance for the selected filters.",
    )
    dataset = get_active_dataset()
    if dataset is None:
        _empty_state()
        return
    found = capability_for(dataset, "regional")
    if found is None or not found.available:
        _unavailable(
            found.reason if found is not None else "Regional analytics needs sales and one of country, region, state, or city."
        )
        return
    levels = supported_levels(dataset.frame.columns)
    if not levels:
        _unavailable("Regional analytics needs sales and one of country, region, state, or city.")
        return
    selected_dates = _dates(dataset.frame, dataset.dataset_id)
    if selected_dates is None:
        return
    start, end = selected_dates
    country = _country(dataset.frame, dataset.dataset_id, start, end)
    region = _region(dataset.frame, dataset.dataset_id, start, end, country)
    level = _level(dataset.dataset_id, levels)
    limit = _limit(dataset.dataset_id)
    try:
        model = load_regions(
            get_analytics_cache(),
            dataset.dataset_id,
            dataset.frame,
            start,
            end,
            country,
            region,
            level,
            limit,
        )
    except OverviewRangeError as exc:
        st.error(str(exc))
        return
    render_kpi_cards(tuple((item.label, item.value, item.note) for item in model.kpis))
    for note in model.notes:
        st.caption(note)
    if render_empty_date_notice(model.notes):
        return
    render_page_reading(model.explanation, model.insight)
    st.markdown("**Geographic performance**")
    _charts((model.margin_chart, model.quantity_chart, model.sales_contribution, model.profit_contribution, model.cumulative))
    render_data_table(model.performance_table, empty_message="No recorded location is in the selected filters.")
    st.markdown("**Top and bottom locations**")
    _charts((model.top_by_sales, model.bottom_by_sales, model.top_by_profit, model.bottom_by_profit))
    st.markdown("**Loss-making locations**")
    if model.loss_csv is None:
        st.info("Loss-making locations need a recorded profit column. Profit is not calculated from cost.")
    elif model.loss_table.empty:
        st.info("No location has a profit total below zero in the selected filters.")
    else:
        minimum = DEFAULT_THRESHOLDS.min_group_lines
        st.caption(
            "This is every selected-level location whose recorded profit total is below zero, "
            f"including locations with fewer than {minimum} order lines. "
            "These entries are recorded losses. They are not necessarily stable performance patterns. "
            f"Diagnostic comparisons use at least {minimum} order lines before a location is called underperforming."
        )
        if model.loss_chart is not None:
            render_series_chart(model.loss_chart)
        render_data_table(model.loss_table, empty_message="No loss-making locations are in the selected filters.")
    if model.diagnostic_table is not None:
        st.markdown("**Profitability diagnostics**")
        if model.diagnostic_note:
            st.caption(model.diagnostic_note)
        for line in model.diagnostic_highlights:
            st.caption(line)
        render_data_table(
            model.diagnostic_table,
            empty_message="No region, state, or city meets the line-count and sales rules for a profitability comparison.",
        )
    st.markdown("**Missing geography**")
    st.caption(
        "Named sales stay with the recorded place. Sales with no recorded name stay in the reconciliation "
        "and are not assigned to a place. Coverage uses recorded names, not coordinates or postal addresses."
    )
    render_data_table(model.reconciliation, empty_message="No geographic column is available for reconciliation.")
    files = tuple(
        item
        for item in (
            ("Download country performance", "country_performance.csv", model.country_csv),
            ("Download regional performance", "regional_performance.csv", model.region_csv),
            ("Download state performance", "state_performance.csv", model.state_csv),
            ("Download city performance", "city_performance.csv", model.city_csv),
            ("Download selected geographic performance", "selected_geographic_performance.csv", model.selected_csv),
            ("Download loss-making locations", "loss_making_locations.csv", model.loss_csv),
            ("Download geographic contribution", "geographic_contribution.csv", model.contribution_csv),
            ("Download profitability diagnostics", "geographic_profitability_diagnostics.csv", model.diagnostic_csv),
        )
        if item[2] is not None
    )
    render_csv_downloads(files)


def _dates(frame: pd.DataFrame, dataset_id: str) -> tuple[date | None, date | None] | None:
    if "order_date" not in frame.columns:
        st.caption("This dataset has no order date, so the regional view is not limited by date.")
        return None, None
    bounds = order_date_bounds(frame)
    if bounds is None:
        st.caption("No order date is recorded, so the regional view is not limited by date.")
        return None, None
    selected = render_order_date_filter(
        earliest=bounds[0],
        latest=bounds[1],
        dataset_id=dataset_id,
        shared=True,
    )
    if selected is None:
        return None
    return selected


def _country(frame: pd.DataFrame, dataset_id: str, start: date | None, end: date | None) -> str | None:
    options = country_filter_options(frame, start, end)
    if not options:
        return None
    choices = ["All countries", *options]
    key = restore_widget("regions", "country", dataset_id, "All countries", allowed=choices)
    selected = st.selectbox("Country", choices, key=key)
    retain_widget("regions", "country", dataset_id)
    if selected == "All countries":
        return None
    return str(selected)


def _region(
    frame: pd.DataFrame,
    dataset_id: str,
    start: date | None,
    end: date | None,
    country: str | None,
) -> str | None:
    options = region_filter_options(frame, start, end, country)
    if not options:
        return None
    labels = {token: label for label, token in options}
    choices = ["All regions", *labels]
    key = restore_widget("regions", "region", dataset_id, "All regions", allowed=choices)
    selected = st.selectbox("Region", choices, format_func=lambda value: labels.get(value, value), key=key)
    retain_widget("regions", "region", dataset_id)
    if selected == "All regions":
        return None
    return str(selected)


def _level(dataset_id: str, levels: tuple[tuple[str, str], ...]) -> str:
    labels = [label for _name, label in levels]
    preferred = "Region" if "Region" in labels else labels[0]
    key = restore_widget("regions", "level", dataset_id, preferred, allowed=labels)
    selected = st.selectbox("Geographic level", labels, key=key)
    retain_widget("regions", "level", dataset_id)
    return next(name for name, label in levels if label == selected)


def _limit(dataset_id: str) -> int:
    key = restore_widget("regions", "limit", dataset_id, DEFAULT_LIMIT)
    selected = int(st.number_input("Locations to show", min_value=1, max_value=50, step=1, key=key))
    retain_widget("regions", "limit", dataset_id)
    return selected


def _charts(charts: tuple) -> None:
    available = tuple(chart for chart in charts if chart is not None)
    for index in range(0, len(available), 2):
        columns = st.columns(2)
        with columns[0]:
            render_series_chart(available[index])
        if index + 1 < len(available):
            with columns[1]:
                render_series_chart(available[index + 1])


def _empty_state() -> None:
    with st.container(border=True):
        st.markdown("**No active dataset**")
        st.write(
            "Upload a CSV or Excel export and validate it. Regional analytics uses that canonical table "
            "for this session and does not write the file to disk."
        )
        st.button("Open Data Upload", type="primary", on_click=_open_data_upload)


def _unavailable(reason: str) -> None:
    with st.container(border=True):
        st.markdown("**Regional analytics is unavailable**")
        st.markdown("Regional analytics needs sales and at least one of country, region, state, or city.")
        st.markdown(reason)


def _open_data_upload() -> None:
    """Open the session upload screen. No dataset is invented."""
    st.session_state["show_retailer_upload"] = True


if __name__ == "__main__":
    render_as_standalone(render)
