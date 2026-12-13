"""Shipping analytics."""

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
from dashboard.shipping_data import ShippingModel, choice_values, load_shipping
from dashboard.state import capability_for, get_active_dataset, get_analytics_cache
from src.analytics.aggregates import format_currency
from src.analytics.shipping import DEFAULT_THRESHOLD_DAYS


def render() -> None:
    """Render order-to-shipment duration and ship-mode performance for the active dataset."""
    render_heading(
        "Analytics",
        "Shipping Analytics",
        "Order-to-shipment duration and ship-mode performance for the selected filters.",
    )
    dataset = get_active_dataset()
    if dataset is None:
        _empty_state()
        return
    found = capability_for(dataset, "shipping")
    if found is None or not found.available:
        _unavailable(
            found.reason
            if found is not None
            else "Shipping analytics needs order_date and at least one of ship_date or ship_mode."
        )
        return
    selected_dates = _dates(dataset.frame, dataset.dataset_id)
    if selected_dates is None:
        return
    start, end = selected_dates
    ship_mode = _choice(dataset.frame, dataset.dataset_id, "ship_mode", "Ship mode", "All ship modes", start, end)
    region = _choice(dataset.frame, dataset.dataset_id, "region", "Region", "All regions", start, end)
    threshold = _threshold(dataset.dataset_id)
    try:
        model = load_shipping(
            get_analytics_cache(),
            dataset.dataset_id,
            dataset.frame,
            start,
            end,
            ship_mode,
            region,
            threshold,
        )
    except OverviewRangeError as exc:
        st.error(str(exc))
        return
    render_kpi_cards(tuple((item.label, item.value, item.note) for item in model.kpis))
    for note in model.notes:
        st.caption(note)
    if render_empty_date_notice(model.notes):
        render_csv_downloads((("Download shipping overview", "shipping_overview.csv", model.overview_csv),))
        return
    render_page_reading(model.explanation, model.insight)
    st.markdown("**Ship mode**")
    if model.mode_note:
        st.caption(model.mode_note)
    if model.split_mode_count:
        st.caption(
            f"{model.split_mode_count:,} orders have conflicting ship modes. "
            "Those orders are not placed in one mode, and their line sales stay on the recorded lines."
        )
    _charts((model.orders_by_mode, model.sales_by_mode, model.margin_by_mode, model.duration_by_mode))
    render_data_table(model.mode_table, empty_message="Ship mode is not in this dataset.")
    st.markdown("**Order-to-shipment duration**")
    if model.duration_note:
        st.caption(model.duration_note)
    _charts((model.orders_by_duration, model.sales_by_duration))
    render_data_table(model.duration_table, empty_message="No order has one valid order-to-shipment duration.")
    st.markdown("**Duration threshold**")
    st.caption(
        f"Within threshold means {model.threshold_days} calendar days or fewer. "
        "Above threshold means a longer recorded duration. "
        "This cutoff is an analytical benchmark, not a carrier commitment, and neither group means a shipment was late."
    )
    if model.threshold_note:
        st.caption(model.threshold_note)
    if model.above_share is not None:
        st.caption(f"Orders above the threshold: {model.above_share:.1%} of orders with a valid duration.")
    if model.excluded_order_count:
        sales = "" if model.excluded_sales is None else f" Their sales are {format_currency(model.excluded_sales)}."
        st.caption(
            f"{model.excluded_order_count:,} orders have no valid duration and are outside both groups.{sales}"
        )
    _charts((model.orders_by_threshold, model.sales_by_threshold))
    render_data_table(model.threshold_table, empty_message="Order threshold groups need order_id and ship_date.")
    if not model.default_thresholds.empty:
        st.caption("Default inclusive cutoffs of 0, 2, and 5 calendar days, from the shipping engine.")
        render_data_table(model.default_thresholds, empty_message="No default duration cutoffs are available.")
    _dimension("Shipping by region", model.region_note, (model.region_sales, model.region_duration), model.region_table, "Region is not in this dataset.")
    _dimension(
        "Shipping by customer segment",
        model.segment_note,
        (model.segment_sales, model.segment_duration),
        model.segment_table,
        "Customer segment is not in this dataset.",
    )
    st.markdown("**Shipping data quality**")
    st.caption(
        "Orders with conflicting or incomplete values can be left out of an order-level group. "
        "Their line sales remain on the recorded lines. An inconsistent order is not assigned to one ship mode or one duration."
    )
    _quality(model)
    if model.inconsistent_table.empty:
        st.caption("No order has inconsistent order dates or ship dates.")
    else:
        st.caption("These orders have inconsistent dates and were not given a duration.")
        render_data_table(model.inconsistent_table, empty_message="No inconsistent orders were found.")
    render_csv_downloads(
        (
            ("Download shipping overview", "shipping_overview.csv", model.overview_csv),
            ("Download shipping duration distribution", "shipping_duration_distribution.csv", model.duration_csv),
            ("Download shipping mode performance", "shipping_mode_performance.csv", model.mode_csv),
            ("Download threshold analysis", "shipping_threshold_analysis.csv", model.threshold_csv),
            ("Download regional shipping performance", "shipping_by_region.csv", model.region_csv),
            ("Download customer-segment shipping performance", "shipping_by_customer_segment.csv", model.segment_csv),
            ("Download inconsistent orders", "inconsistent_orders.csv", model.inconsistent_csv),
        )
    )


def _quality(model: ShippingModel) -> None:
    missing_orders = "unavailable" if model.missing_order_date_orders is None else f"{model.missing_order_date_orders:,} orders"
    missing_ship_orders = next(item.value for item in model.kpis if item.label == "Orders Missing Shipping Dates")
    invalid_orders = next(item.value for item in model.kpis if item.label == "Orders with Invalid Shipping Durations")
    ship_text = missing_ship_orders if missing_ship_orders == "Unavailable" else f"{missing_ship_orders} orders"
    invalid_text = invalid_orders if invalid_orders == "Unavailable" else f"{invalid_orders} orders"
    inconsistent = "unavailable" if model.inconsistent_order_count is None else f"{model.inconsistent_order_count:,}"
    st.caption(
        f"Missing order dates: {missing_orders}, {model.missing_order_date_lines:,} lines. "
        f"Missing ship dates: {ship_text}, {model.missing_ship_date_lines:,} lines. "
        f"Invalid durations: {invalid_text}, {model.invalid_duration_lines:,} lines. "
        f"Inconsistent dates: {inconsistent} orders. "
        f"Lines with no order id: {model.unidentified_line_count:,}."
    )


def _dates(frame: pd.DataFrame, dataset_id: str) -> tuple[date | None, date | None] | None:
    bounds = order_date_bounds(frame)
    if bounds is None:
        st.caption("No order date is recorded, so the shipping view is not limited by date.")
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


def _choice(
    frame: pd.DataFrame,
    dataset_id: str,
    column: str,
    label: str,
    all_label: str,
    start: date | None,
    end: date | None,
) -> str | None:
    if column not in frame.columns:
        return None
    options = choice_values(frame, column, start, end)
    choices = [all_label, *options]
    key = restore_widget("shipping", column, dataset_id, all_label, allowed=choices)
    selected = st.selectbox(label, choices, key=key)
    retain_widget("shipping", column, dataset_id)
    if selected == all_label:
        return None
    return str(selected)


def _threshold(dataset_id: str) -> int:
    key = restore_widget("shipping", "threshold", dataset_id, DEFAULT_THRESHOLD_DAYS)
    selected = int(st.number_input("Duration threshold (calendar days)", min_value=0, max_value=365, step=1, key=key))
    retain_widget("shipping", "threshold", dataset_id)
    return selected


def _dimension(title: str, note: str | None, charts: tuple, table: pd.DataFrame, empty_message: str) -> None:
    st.markdown(f"**{title}**")
    if note:
        st.caption(note)
    _charts(charts)
    render_data_table(table, empty_message=empty_message)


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
            "Upload a CSV or Excel export and validate it. Shipping analytics uses that canonical table "
            "for this session and does not write the file to disk."
        )
        st.button("Open Data Upload", type="primary", on_click=_open_data_upload)


def _unavailable(reason: str) -> None:
    with st.container(border=True):
        st.markdown("**Shipping analytics is unavailable**")
        st.markdown("Shipping analytics needs order_date and at least one of ship_date or ship_mode.")
        st.markdown(reason)


def _open_data_upload() -> None:
    """Open the session upload screen. No dataset is invented."""
    st.session_state["show_retailer_upload"] = True


if __name__ == "__main__":
    render_as_standalone(render)
