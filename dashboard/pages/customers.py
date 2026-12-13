"""Customer analytics."""

from __future__ import annotations

from datetime import date

import pandas as pd
import streamlit as st

from dashboard.components.charts import render_series_chart
from dashboard.components.empty_selection import render_empty_date_notice
from dashboard.components.export import render_csv_downloads
from dashboard.components.filters import render_order_date_filter, restore_widget, retain_widget, dataset_widget_key
from dashboard.components.header import render_heading
from dashboard.components.insight import render_page_reading
from dashboard.components.kpi import render_kpi_cards
from dashboard.components.tables import render_data_table
from dashboard.customer_data import (
    DEFAULT_LIMIT,
    CustomerModel,
    available_segments,
    load_customers,
    orders_for_customer,
)
from dashboard.overview_data import OverviewRangeError, order_date_bounds, slice_by_order_date
from dashboard.page_support import render_as_standalone
from dashboard.state import capability_for, get_active_dataset, get_analytics_cache


def render() -> None:
    """Render customer performance, repeat purchasing, and RFM for the active dataset."""
    render_heading(
        "Analytics",
        "Customer Analytics",
        "Identified customers, repeat purchasing, and RFM segments for the selected order dates.",
    )
    dataset = get_active_dataset()
    if dataset is None:
        _empty_state()
        return
    found = capability_for(dataset, "customer")
    if found is None or not found.available:
        _unavailable(found.reason if found is not None else "Customer analytics needs customer_id, order_date, and sales.")
        return
    selected_dates = _dates(dataset.frame, dataset.dataset_id)
    if selected_dates is None:
        return
    start, end = selected_dates
    segment = _segment(dataset.frame, dataset.dataset_id, start, end)
    limit = _limit(dataset.dataset_id)
    try:
        model = load_customers(
            get_analytics_cache(),
            dataset.dataset_id,
            dataset.frame,
            start,
            end,
            segment,
            limit,
        )
    except OverviewRangeError as exc:
        st.error(str(exc))
        return
    render_kpi_cards(tuple((item.label, item.value, None if item.available else item.note) for item in model.kpis))
    for note in model.notes:
        st.caption(note)
    if render_empty_date_notice(model.notes):
        render_csv_downloads(
            (
                ("Download customer performance", "customer_performance.csv", model.performance_csv),
                ("Download customer contribution", "customer_contribution.csv", model.contribution_csv),
            )
        )
        return
    render_page_reading(model.explanation, model.insight)
    st.markdown("**Customer rankings**")
    _charts((model.top_by_sales, model.top_by_profit, model.top_by_orders, model.sales_contribution, model.profit_contribution))
    render_data_table(model.performance_table, empty_message="No identified customers are in the selected filters.")
    st.markdown("**Repeat purchasing**")
    if model.one_time_count is None:
        st.info("Repeat purchasing needs order_id. Order lines were not counted as orders.")
    else:
        st.caption(
            f"One-time customers: {model.one_time_count:,}. "
            f"Repeat customers: {model.repeat_count:,}. "
            "A repeat customer has at least two unambiguous orders."
        )
        if model.frequency is not None:
            render_series_chart(model.frequency)
    st.markdown("**RFM segmentation**")
    if model.reference_label:
        st.caption(model.reference_label)
    if model.rfm_note and "not assigned" in model.rfm_note:
        st.info(model.rfm_note)
    elif model.rfm_note:
        st.caption(model.rfm_note)
    _charts((model.segment_sizes, model.segment_sales))
    render_data_table(model.rfm_table, empty_message="RFM scores are not available for the selected filters.")
    _history(model, dataset.dataset_id)
    st.markdown("**Ambiguous orders**")
    if model.ambiguous_table.empty:
        st.caption("No order contains more than one customer id. Lines with no customer id are excluded and are not given an identity.")
    else:
        st.warning(
            "These orders name more than one customer id. Their lines are excluded from every customer total "
            "and were not assigned to one id."
        )
        render_data_table(model.ambiguous_table, empty_message="No ambiguous orders were found.")
    history = _selected_orders(model, dataset.dataset_id)
    st.caption(
        "customer_contribution.csv uses the contribution percentages shown for the selected dates. "
        "The segment filter does not change those denominators."
    )
    files = [
        ("Download customer performance", "customer_performance.csv", model.performance_csv),
        ("Download customer contribution", "customer_contribution.csv", model.contribution_csv),
    ]
    if model.rfm_csv is not None:
        files.append(("Download RFM segmentation", "customer_rfm.csv", model.rfm_csv))
    files.append(("Download customer order history", "customer_order_history.csv", history.to_csv(index=False)))
    if model.ambiguous_csv is not None:
        files.append(("Download ambiguous orders", "ambiguous_orders.csv", model.ambiguous_csv))
    render_csv_downloads(tuple(files))


def _dates(frame: pd.DataFrame, dataset_id: str) -> tuple[date | None, date | None] | None:
    bounds = order_date_bounds(frame)
    if bounds is None:
        st.caption("No order date is recorded, so the customer view is not limited by date.")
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


def _segment(frame: pd.DataFrame, dataset_id: str, start: date | None, end: date | None) -> str | None:
    scoped = slice_by_order_date(frame, start, end) if start is not None and end is not None else frame
    segments = available_segments(scoped)
    if not segments:
        return None
    options = ["All segments", *segments]
    key = restore_widget("customers", "segment", dataset_id, "All segments", allowed=options)
    selected = st.selectbox("Customer segment", options, key=key)
    retain_widget("customers", "segment", dataset_id)
    if selected == "All segments":
        return None
    return str(selected)


def _limit(dataset_id: str) -> int:
    key = restore_widget("customers", "limit", dataset_id, DEFAULT_LIMIT)
    selected = int(st.number_input("Customers to show", min_value=1, max_value=50, step=1, key=key))
    retain_widget("customers", "limit", dataset_id)
    return selected


def _history(model: CustomerModel, dataset_id: str) -> None:
    st.markdown("**Customer order history**")
    labels = model.customer_labels
    if not labels:
        st.info("No identified customer is available for an order history.")
        return
    options = [customer_id for customer_id, _label in labels]
    names = dict(labels)
    key = restore_widget("customers", "history", dataset_id, options[0], allowed=options)
    selected = st.selectbox("Customer", options, format_func=lambda value: names.get(value, value), key=key)
    retain_widget("customers", "history", dataset_id)
    table = orders_for_customer(model.orders_table, str(selected))
    columns = [name for name in ("order_id", "order_date", "sales", "profit") if name in table.columns]
    render_data_table(
        table.loc[:, columns] if columns else table,
        empty_message="This customer has no unambiguous orders in the selected filters.",
    )


def _selected_orders(model: CustomerModel, dataset_id: str) -> pd.DataFrame:
    key = dataset_widget_key("customers", "history", dataset_id)
    selected = st.session_state.get(key)
    if not selected:
        return model.orders_table
    return orders_for_customer(model.orders_table, str(selected))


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
            "Upload a CSV or Excel export and validate it. Customer analytics uses that canonical table "
            "for this session and does not write the file to disk."
        )
        st.button("Open Data Upload", type="primary", on_click=_open_data_upload)


def _unavailable(reason: str) -> None:
    with st.container(border=True):
        st.markdown("**Customer analytics is unavailable**")
        st.markdown("Customer analytics needs customer_id, order_date, and sales.")
        st.markdown(reason)


def _open_data_upload() -> None:
    """Open the session upload screen. No dataset is invented."""
    st.session_state["show_retailer_upload"] = True


if __name__ == "__main__":
    render_as_standalone(render)
