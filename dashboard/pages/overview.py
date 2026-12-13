"""Executive overview."""

from __future__ import annotations

import streamlit as st

from dashboard.components.charts import render_series_chart
from dashboard.components.empty_selection import date_selection_is_empty, render_empty_date_notice
from dashboard.components.filters import render_order_date_filter, restore_widget, retain_widget
from dashboard.components.insight import render_page_reading
from dashboard.components.header import render_heading
from dashboard.components.kpi import render_kpi_cards
from dashboard.overview_data import (
    DEFAULT_PERIOD,
    PERIOD_CHOICES,
    ChartSeries,
    OverviewRangeError,
    load_overview,
    order_date_bounds,
)
from dashboard.page_support import render_as_standalone
from dashboard.state import get_active_dataset, get_analytics_cache
from src.analytics.aggregates import (
    AVERAGE_DISCOUNT_DEFINITION,
    AVERAGE_ORDER_VALUE_DEFINITION,
    PROFIT_MARGIN_DEFINITION,
)


def render() -> None:
    """Render executive KPIs and summary charts for the active dataset."""
    render_heading(
        "Overview",
        "Executive Overview",
        "Business performance for the selected order dates.",
    )
    dataset = get_active_dataset()
    if dataset is None:
        _empty_state()
        return
    bounds = order_date_bounds(dataset.frame)
    if bounds is None:
        st.warning("This dataset has no recorded order dates, so the overview cannot choose a date range.")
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
    labels = [label for label, _period in PERIOD_CHOICES]
    period_key = restore_widget("overview", "period", dataset.dataset_id, "Monthly", allowed=labels)
    selected_label = st.radio(
        "Sales trend period",
        labels,
        horizontal=True,
        key=period_key,
    )
    retain_widget("overview", "period", dataset.dataset_id)
    period = dict(PERIOD_CHOICES).get(str(selected_label), DEFAULT_PERIOD)
    try:
        model = load_overview(get_analytics_cache(), dataset.dataset_id, dataset.frame, start, end, period)
    except OverviewRangeError as exc:
        st.error(str(exc))
        return
    render_kpi_cards(
        tuple((item.label, item.value, None if item.available else item.note) for item in model.kpis)
    )
    empty_dates = date_selection_is_empty(model.notes)
    if not empty_dates:
        render_page_reading(model.explanation, model.insight)
        _render_trends(model.trend, model.profit_trend)
        wide = tuple(chart for chart in model.charts if chart.wide)
        compact = tuple(chart for chart in model.charts if not chart.wide)
        for chart in wide:
            render_series_chart(chart)
        for left, right in _pairs(compact):
            columns = st.columns(2)
            with columns[0]:
                render_series_chart(left)
            if right is not None:
                with columns[1]:
                    render_series_chart(right)
    st.markdown('<p class="section-title">Dataset detail</p>', unsafe_allow_html=True)
    render_kpi_cards(tuple((item.label, item.value, item.note) for item in model.secondary))
    for note in model.notes:
        st.caption(note)
    if empty_dates:
        render_empty_date_notice(model.notes)
    if model.omitted:
        st.caption("Omitted from this overview: " + " ".join(model.omitted))
    with st.expander("How these measures are calculated"):
        st.markdown(
            "\n".join(
                (
                    f"- {PROFIT_MARGIN_DEFINITION}",
                    f"- {AVERAGE_ORDER_VALUE_DEFINITION}",
                    f"- {AVERAGE_DISCOUNT_DEFINITION}",
                    "- Total orders counts distinct order ids. A line is not an order.",
                    "- Total order lines counts every row in the selected dates. Lines with no order date stay outside the range.",
                    "- Missing profit coverage counts lines whose profit is missing or not a finite number. A recorded profit of zero is recorded profit. The share divides that count by all selected order lines.",
                    "- Category and region charts use the sales and profit already summed for those groups.",
                )
            )
        )
    with st.expander("Download overview figures"):
        st.caption(
            "This CSV contains the measures shown for the selected order dates. "
            "The source dataset is not changed."
        )
        st.download_button(
            "Download overview summary",
            data=model.summary_csv,
            file_name="overview_summary.csv",
            mime="text/csv",
        )


def _empty_state() -> None:
    with st.container(border=True):
        st.markdown("**No validated dataset**")
        st.write(
            "Upload a CSV or Excel export and validate it. The overview uses that canonical table "
            "for this session and does not write the file to disk."
        )
        st.button("Open Data Upload", type="primary", on_click=_open_data_upload)
    first, second, third = st.columns(3)
    with first:
        with st.container(border=True):
            st.markdown("**1. Upload**")
            st.write("Bring in a transaction export. The original file remains unchanged.")
    with second:
        with st.container(border=True):
            st.markdown("**2. Map columns**")
            st.write("Confirm how the source headers match the canonical fields.")
    with third:
        with st.container(border=True):
            st.markdown("**3. Validate**")
            st.write("A ready validation becomes the active dataset for this overview.")


def _render_trends(sales: ChartSeries | None, profit: ChartSeries | None) -> None:
    if sales is None:
        st.info("No dated sales are available for this range. Missing periods are not filled in.")
        return
    if profit is None:
        render_series_chart(sales)
        return
    columns = st.columns(2)
    with columns[0]:
        render_series_chart(sales)
    with columns[1]:
        render_series_chart(profit)


def _pairs(items: tuple) -> list[tuple]:
    rows = []
    for index in range(0, len(items), 2):
        right = items[index + 1] if index + 1 < len(items) else None
        rows.append((items[index], right))
    return rows


def _open_data_upload() -> None:
    """Open the session upload screen. No dataset is invented."""
    st.session_state["show_retailer_upload"] = True


if __name__ == "__main__":
    render_as_standalone(render)
