"""Sales analytics."""

from __future__ import annotations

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
from dashboard.sales_data import (
    DEFAULT_GROWTH,
    DEFAULT_TREND,
    GROWTH_CHOICES,
    TREND_CHOICES,
    ComparisonView,
    SalesModel,
    load_sales,
)
from dashboard.state import capability_for, get_active_dataset, get_analytics_cache
from src.analytics.aggregates import PROFIT_MARGIN_DEFINITION

_DOWNLOAD_NAMES = {"day": "daily", "month": "monthly", "quarter": "quarterly", "year": "yearly"}


def render() -> None:
    """Render sales trends, growth, and seasonality for the active dataset."""
    render_heading(
        "Analytics",
        "Sales Analytics",
        "Order dates, sales, and how those sales differ by period, region, category, and customer segment.",
    )
    dataset = get_active_dataset()
    if dataset is None:
        _empty_state()
        return
    found = capability_for(dataset, "sales")
    if found is None or not found.available:
        _unavailable(found.reason if found is not None else "Sales analytics needs order_date and sales.")
        return
    bounds = order_date_bounds(dataset.frame)
    if bounds is None:
        st.warning("This dataset has no recorded order dates, so the sales view cannot choose a date range.")
        return
    selected = render_order_date_filter(
        earliest=bounds[0],
        latest=bounds[1],
        dataset_id=dataset.dataset_id,
        shared=True,
    )
    if selected is None:
        return
    start, end = selected
    period = _choice("Sales trend grain", TREND_CHOICES, "Monthly", "trend", dataset.dataset_id, DEFAULT_TREND)
    growth = _choice(
        "Growth comparison",
        GROWTH_CHOICES,
        "Month-over-month",
        "growth",
        dataset.dataset_id,
        DEFAULT_GROWTH,
    )
    try:
        model = load_sales(
            get_analytics_cache(),
            dataset.dataset_id,
            dataset.frame,
            start,
            end,
            period,
            growth,
        )
    except OverviewRangeError as exc:
        st.error(str(exc))
        return
    render_kpi_cards(tuple((item.label, item.value, None if item.available else item.note) for item in model.kpis))
    for note in model.notes:
        st.caption(note)
    if render_empty_date_notice(model.notes):
        _render_sales_reference(model, period)
        return
    render_page_reading(model.explanation, model.insight)
    st.markdown('<p class="section-title">Sales and profit over time</p>', unsafe_allow_html=True)
    if model.trend is None:
        st.info("No dated sales are available for this range. Missing periods are not filled in.")
    else:
        if model.profit_trend is None:
            render_series_chart(model.trend)
        else:
            left, right = st.columns(2)
            with left:
                render_series_chart(model.trend)
            with right:
                render_series_chart(model.profit_trend)
    st.markdown('<p class="section-title">Growth</p>', unsafe_allow_html=True)
    if model.growth is None:
        st.info(
            "Growth is omitted when the previous calendar period has no sales or its sales are zero. "
            "Those values are not filled in."
        )
    else:
        render_series_chart(model.growth)
    st.markdown("**Calendar seasonality**")
    columns = st.columns(2)
    with columns[0]:
        if model.calendar_month is None:
            st.info("No calendar-month sales are available in this range.")
        else:
            render_series_chart(model.calendar_month)
    with columns[1]:
        if model.calendar_quarter is None:
            st.info("No calendar-quarter sales are available in this range.")
        else:
            render_series_chart(model.calendar_quarter)
    if model.comparisons:
        st.markdown('<p class="section-title">Comparisons</p>', unsafe_allow_html=True)
        for comparison in model.comparisons:
            _render_comparison(comparison)
    st.markdown("**Highest and lowest periods**")
    visible = tuple(item for item in model.extremes if item.visible and item.period and item.sales)
    if visible:
        render_kpi_cards(tuple((item.label, f"{item.period} · {item.sales}", None) for item in visible))
    else:
        st.info("Highest and lowest periods are hidden until at least two recorded periods can be compared.")
    if model.extreme_note:
        st.caption(model.extreme_note)
    _render_sales_reference(model, period)


def _render_sales_reference(model: SalesModel, period: str) -> None:
    """Show measure definitions and the CSV downloads for the current selection."""
    with st.expander("How these measures are calculated"):
        st.markdown(
            "\n".join(
                (
                    f"- {PROFIT_MARGIN_DEFINITION}",
                    "- Average order value = Total sales / Distinct orders.",
                    "- Average daily sales divides dated sales by the number of distinct order dates.",
                    "- A partial calendar year does not cover 1 January through 31 December.",
                    "- Growth is the change against the previous calendar period. A missing or zero previous period is omitted.",
                    "- Sales contribution is group sales divided by selected sales. It is omitted when selected sales are zero.",
                    "- A category or segment margin uses only lines in that group with both recorded profit and recorded sales. It is omitted when those sales are zero.",
                    "- Average order value for a segment is that segment's sales divided by the distinct orders counted in the segment.",
                )
            )
        )
    with st.expander("Download sales figures"):
        render_csv_downloads(
            (
                ("Download sales summary", "sales_summary.csv", model.summary_csv),
                (f"Download {_DOWNLOAD_NAMES[period]} sales", f"sales_by_{period}.csv", model.period_csv),
                *(
                    (item.csv_label, item.csv_name, item.csv_text)
                    for item in model.comparisons
                    if item.csv_text
                ),
            )
        )


def _render_comparison(comparison: ComparisonView) -> None:
    """Render one region, category, or segment comparison."""
    st.markdown(f"**{comparison.title}**")
    if comparison.note:
        st.caption(comparison.note)
    for line in comparison.highlights:
        st.caption(line)
    charts = tuple(
        chart
        for chart in (
            comparison.sales_chart,
            comparison.share_chart,
            comparison.margin_chart,
            comparison.extra_chart,
        )
        if chart is not None
    )
    if not charts:
        st.info(comparison.empty_message)
        return
    for offset in range(0, len(charts), 2):
        pair = charts[offset : offset + 2]
        columns = st.columns(len(pair))
        for column, chart in zip(columns, pair, strict=True):
            with column:
                render_series_chart(chart)
    render_data_table(comparison.display_table, empty_message=comparison.empty_message)


def _choice(
    label: str,
    choices: tuple[tuple[str, str], ...],
    default_label: str,
    prefix: str,
    dataset_id: str,
    default_period: str,
) -> str:
    labels = [name for name, _period in choices]
    key = restore_widget("sales", prefix, dataset_id, default_label, allowed=labels)
    selected = st.radio(label, labels, horizontal=True, key=key)
    retain_widget("sales", prefix, dataset_id)
    return dict(choices).get(str(selected), default_period)


def _empty_state() -> None:
    with st.container(border=True):
        st.markdown("**No active dataset**")
        st.write(
            "Upload a CSV or Excel export and validate it. Sales analytics uses that canonical table "
            "for this session and does not write the file to disk."
        )
        st.button("Open Data Upload", type="primary", on_click=_open_data_upload)


def _unavailable(reason: str) -> None:
    with st.container(border=True):
        st.markdown("**Sales analytics is unavailable**")
        st.markdown("Sales analytics needs order_date and sales.")
        st.markdown(reason)


def _open_data_upload() -> None:
    """Open the session upload screen. No dataset is invented."""
    st.session_state["show_retailer_upload"] = True


if __name__ == "__main__":
    render_as_standalone(render)
