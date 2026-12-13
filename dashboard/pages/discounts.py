"""Discount analytics."""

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
from dashboard.discount_data import (
    DiscountBandInputError,
    choice_values,
    default_band_text,
    load_discounts,
    parse_discount_bands,
)
from dashboard.overview_data import OverviewRangeError, order_date_bounds
from dashboard.page_support import render_as_standalone
from dashboard.state import capability_for, get_active_dataset, get_analytics_cache
from src.analytics.discounts import DEFAULT_DISCOUNT_BANDS


def render() -> None:
    """Render recorded discounts and discount bands for the active dataset."""
    render_heading(
        "Analytics",
        "Discount Analytics",
        "Recorded discounts, discount bands, customer segments, products, and observed profit for the selected filters.",
    )
    dataset = get_active_dataset()
    if dataset is None:
        _empty_state()
        return
    found = capability_for(dataset, "discount")
    if found is None or not found.available:
        _unavailable(found.reason if found is not None else "Discount analytics needs discount and sales.")
        return
    selected_dates = _dates(dataset.frame, dataset.dataset_id)
    if selected_dates is None:
        return
    start, end = selected_dates
    category = _choice(dataset.frame, dataset.dataset_id, "category", "Category", "All categories", start, end)
    region = _choice(dataset.frame, dataset.dataset_id, "region", "Region", "All regions", start, end)
    bands = _bands(dataset.dataset_id)
    if bands is None:
        return
    try:
        model = load_discounts(
            get_analytics_cache(),
            dataset.dataset_id,
            dataset.frame,
            start,
            end,
            category,
            region,
            bands,
        )
    except OverviewRangeError as exc:
        st.error(str(exc))
        return
    render_kpi_cards(tuple((item.label, item.value, None if item.available else item.note) for item in model.kpis))
    for note in model.notes:
        st.caption(note)
    if render_empty_date_notice(model.notes):
        render_csv_downloads((("Download discount overview", "discount_overview.csv", model.overview_csv),))
        return
    render_page_reading(model.explanation, model.insight)
    st.markdown("**Discount distribution**")
    if model.distribution_note:
        st.caption(model.distribution_note)
    _charts((model.lines_by_discount, model.sales_by_discount))
    render_data_table(model.distribution_table, empty_message="No accepted discount value is in the selected filters.")
    st.markdown("**Discount bands**")
    st.caption(f"Default boundaries: {model.default_boundaries}.")
    st.caption(f"Applied boundaries: {model.applied_boundaries}.")
    if model.omitted_bands:
        st.caption("Bands with no accepted discounts are left out of the table: " + ", ".join(model.omitted_bands) + ".")
    if model.band_note:
        st.caption(model.band_note)
    _charts(
        (
            model.sales_by_band,
            model.profit_by_band,
            model.margin_by_band,
            model.average_by_band,
            model.sales_contribution,
            model.profit_contribution,
        )
    )
    render_data_table(model.band_table, empty_message="No accepted discount falls in the configured bands.")
    st.markdown("**Observed profitability**")
    st.caption("Profit-positive, profit-negative, and zero-profit bands describe recorded profit. They do not show that a discount caused that profit.")
    if model.profitability_note:
        st.caption(model.profitability_note)
    elif model.profit_by_band is None and "profit" not in dataset.frame.columns:
        st.info("Discount profitability needs a recorded profit column. Profit is not calculated from cost.")
    _band_list("Profit-positive bands", model.positive_table, "No band has aggregate profit above zero.")
    _band_list("Profit-negative bands", model.negative_table, "No band has aggregate profit below zero.")
    _band_list("Bands with zero profit", model.zero_table, "No band has aggregate profit of exactly zero.")
    st.caption(
        f"Missing discounts: {model.missing_line_count:,} lines"
        + ("" if model.missing_sales is None else f", sales {model.missing_sales:,.2f}")
        + ". Invalid discounts: "
        f"{model.invalid_line_count:,} lines"
        + ("" if model.invalid_sales is None else f", sales {model.invalid_sales:,.2f}")
        + ". Missing and invalid discounts are not treated as zero."
    )
    _dimension("Discount by category", model.category_note, model.category_chart, model.category_table, "Category is not in this dataset.")
    _dimension("Discount by region", model.region_note, (model.region_sales, model.region_discount), model.region_table, "Region is not in this dataset.")
    _dimension(
        "Discount by customer segment",
        model.segment_note,
        (model.segment_sales, model.segment_discount, model.segment_margin, model.segment_discounted_sales),
        model.segment_table,
        "Customer segment is not in this dataset.",
    )
    st.markdown("**Discount by product**")
    if model.product_note:
        st.caption(model.product_note)
    for line in model.product_highlights:
        st.caption(line)
    if model.product_chart is not None:
        render_series_chart(model.product_chart)
    render_data_table(
        model.product_table if model.product_table is not None else pd.DataFrame(),
        empty_message="No product with enough order lines is in the selected filters.",
    )
    render_csv_downloads(
        (
            ("Download discount overview", "discount_overview.csv", model.overview_csv),
            ("Download discount distribution", "discount_distribution.csv", model.distribution_csv),
            ("Download discount-band performance", "discount_band_performance.csv", model.band_csv),
            ("Download discount by category", "discount_by_category.csv", model.category_csv),
            ("Download discount by region", "discount_by_region.csv", model.region_csv),
            ("Download discount by customer segment", "discount_by_customer_segment.csv", model.segment_csv),
            ("Download discount by product", "discount_by_product.csv", model.product_csv),
        )
    )


def _dates(frame: pd.DataFrame, dataset_id: str) -> tuple[date | None, date | None] | None:
    if "order_date" not in frame.columns:
        st.caption("This dataset has no order date, so the discount view is not limited by date.")
        return None, None
    bounds = order_date_bounds(frame)
    if bounds is None:
        st.caption("No order date is recorded, so the discount view is not limited by date.")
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
    options = choice_values(frame, column, start, end)
    if column not in frame.columns:
        return None
    choices = [all_label, *options]
    key = restore_widget("discounts", column, dataset_id, all_label, allowed=choices)
    selected = st.selectbox(label, choices, key=key)
    retain_widget("discounts", column, dataset_id)
    if selected == all_label:
        return None
    return str(selected)


def _bands(dataset_id: str):
    st.caption(
        "Accepted discounts are finite and at least 0. "
        "Values are not rescaled, so a recorded 0.15 and a recorded 15 are different values. "
        "The default bands stop at 100%."
    )
    mode_key = restore_widget("discounts", "band_mode", dataset_id, "Default bands", allowed=["Default bands", "Custom bands"])
    mode = st.selectbox("Discount bands", ["Default bands", "Custom bands"], key=mode_key)
    retain_widget("discounts", "band_mode", dataset_id)
    if mode == "Default bands":
        return DEFAULT_DISCOUNT_BANDS
    text_key = restore_widget("discounts", "band_text", dataset_id, default_band_text())
    text = st.text_area(
        "Custom band boundaries",
        key=text_key,
        help="One band per line: name, lower, upper. Leave the upper bound blank when the band has no maximum.",
    )
    retain_widget("discounts", "band_text", dataset_id)
    try:
        return parse_discount_bands(str(text))
    except DiscountBandInputError as exc:
        st.error(str(exc))
        return None


def _dimension(title: str, note: str | None, charts, table: pd.DataFrame, empty_message: str) -> None:
    st.markdown(f"**{title}**")
    if note:
        st.caption(note)
    if isinstance(charts, tuple):
        _charts(charts)
    elif charts is not None:
        render_series_chart(charts)
    render_data_table(table, empty_message=empty_message)


def _band_list(title: str, table: pd.DataFrame, empty_message: str) -> None:
    st.markdown(f"**{title}**")
    if table.empty or "discount_band" not in table.columns:
        st.caption(empty_message)
        return
    names = ", ".join(str(name) for name in table["discount_band"])
    st.caption(names)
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
            "Upload a CSV or Excel export and validate it. Discount analytics uses that canonical table "
            "for this session and does not write the file to disk."
        )
        st.button("Open Data Upload", type="primary", on_click=_open_data_upload)


def _unavailable(reason: str) -> None:
    with st.container(border=True):
        st.markdown("**Discount analytics is unavailable**")
        st.markdown("Discount analytics needs discount and sales.")
        st.markdown(reason)


def _open_data_upload() -> None:
    """Open the session upload screen. No dataset is invented."""
    st.session_state["show_retailer_upload"] = True


if __name__ == "__main__":
    render_as_standalone(render)
