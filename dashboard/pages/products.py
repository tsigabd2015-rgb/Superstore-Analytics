"""Product analytics."""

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
from dashboard.overview_data import ChartSeries, OverviewRangeError, order_date_bounds, slice_by_order_date
from dashboard.page_support import render_as_standalone
from dashboard.product_data import DEFAULT_LIMIT, DEFAULT_THRESHOLD, load_products
from dashboard.state import capability_for, get_active_dataset, get_analytics_cache
from src.analytics.aggregates import PROFIT_MARGIN_DEFINITION
from src.analytics.explanations import DEFAULT_THRESHOLDS


def render() -> None:
    """Render category, product, and concentration views for the active dataset."""
    render_heading(
        "Analytics",
        "Product Analytics",
        "Category, product, and margin performance for the selected filters.",
    )
    dataset = get_active_dataset()
    if dataset is None:
        _empty_state()
        return
    found = capability_for(dataset, "product")
    if found is None or not found.available:
        _unavailable(found.reason if found is not None else "Product analytics needs sales and a product field.")
        return
    selected_dates = _dates(dataset.frame, dataset.dataset_id)
    if selected_dates is None:
        return
    start, end = selected_dates
    category = _choice(dataset.frame, dataset.dataset_id, "category", "Category", "All categories", start, end, None)
    subcategory = _choice(
        dataset.frame,
        dataset.dataset_id,
        "sub_category",
        "Subcategory",
        "All subcategories",
        start,
        end,
        category,
    )
    limit, threshold = _analysis_controls(dataset.dataset_id)
    try:
        model = load_products(
            get_analytics_cache(),
            dataset.dataset_id,
            dataset.frame,
            start,
            end,
            category,
            subcategory,
            limit,
            threshold,
        )
    except OverviewRangeError as exc:
        st.error(str(exc))
        return
    render_kpi_cards(tuple((item.label, item.value, None if item.available else item.note) for item in model.kpis))
    for note in model.notes:
        st.caption(note)
    if render_empty_date_notice(model.notes):
        _render_product_reference(model)
        return
    render_page_reading(model.explanation, model.insight)
    _section("Category performance", model.category_note, (
        model.sales_by_category,
        model.profit_by_category,
        model.margin_by_category,
    ), model.category_table, "Category is not in this dataset.")
    _section("Subcategory performance", model.subcategory_note, (
        model.sales_by_subcategory,
        model.profit_by_subcategory,
        model.margin_by_subcategory,
        model.top_subcategories,
        model.bottom_subcategories,
    ), model.subcategory_table, "Subcategory is not in this dataset.")
    _section("Product rankings", model.product_note, (
        model.top_by_sales,
        model.top_by_profit,
        model.bottom_by_profit,
    ), model.product_table, "Product rankings need product_id or product_name.")
    st.markdown("**Loss-making products**")
    if model.loss_csv is None:
        st.info("Loss-making products need product_id or product_name, and a recorded profit column.")
    elif model.loss_table.empty:
        st.info("No product has a profit total below zero in the selected filters.")
    else:
        minimum = DEFAULT_THRESHOLDS.min_group_lines
        st.caption(
            "This is every product whose recorded profit total is below zero, "
            f"including products with fewer than {minimum} order lines. "
            "These entries are recorded losses. They are not necessarily stable performance patterns. "
            f"Diagnostic comparisons use at least {minimum} order lines before a product is called underperforming."
        )
        if model.loss_chart is not None:
            render_series_chart(model.loss_chart)
        render_data_table(model.loss_table, empty_message="No loss-making products are in the selected filters.")
    with st.expander("How concentrated is product sales?"):
        if model.pareto is None:
            st.info(model.pareto_note or "Pareto analysis needs product_id or product_name.")
        else:
            render_series_chart(model.pareto)
            if model.pareto_note:
                st.caption(model.pareto_note)
            render_data_table(model.pareto_table, empty_message="No products are available for the Pareto table.")
    with st.expander("Product identity conflicts"):
        if model.conflict_note:
            if model.conflicts.empty:
                st.caption(model.conflict_note)
            else:
                st.warning(model.conflict_note)
                render_data_table(model.conflicts, empty_message="No product identity conflicts were found.")
        else:
            st.caption("Product id and product name are both needed before identity conflicts can be checked.")
    _render_product_reference(model)


def _render_product_reference(model) -> None:
    """Show measure definitions and downloads without the performance charts."""
    with st.expander("How these measures are calculated"):
        st.markdown(
            "\n".join(
                (
                    f"- {PROFIT_MARGIN_DEFINITION}",
                    "- Distinct products use product id when it is present, and product name otherwise.",
                    "- A product name that maps to more than one product id is an identity conflict, not a commercial ranking.",
                    "- Loss-making products are every product whose recorded profit total is below zero, including products with fewer than 5 order lines.",
                    "- Diagnostic comparisons use at least 5 order lines. The complete loss list does not.",
                )
            )
        )
    files = tuple(
        item
        for item in (
            ("Download category performance", "category_performance.csv", model.category_csv),
            ("Download product performance", "product_performance.csv", model.product_csv),
            ("Download loss-making products", "loss_making_products.csv", model.loss_csv),
            ("Download Pareto analysis", "product_pareto.csv", model.pareto_csv),
            ("Download identity conflicts", "product_identity_conflicts.csv", model.conflict_csv),
        )
        if item[2] is not None
    )
    with st.expander("Download product figures"):
        render_csv_downloads(files)


def _dates(frame: pd.DataFrame, dataset_id: str) -> tuple[date | None, date | None] | None:
    if "order_date" not in frame.columns:
        st.caption("This dataset has no order date, so the product view is not limited by date.")
        return None, None
    bounds = order_date_bounds(frame)
    if bounds is None:
        st.caption("No order date is recorded, so the product view is not limited by date.")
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
    category: str | None,
) -> str | None:
    if column not in frame.columns:
        return None
    scoped = slice_by_order_date(frame, start, end) if start is not None and end is not None else frame
    if category and column == "sub_category" and "category" in scoped.columns:
        scoped = scoped.loc[scoped["category"].eq(category)]
    values = sorted(str(value) for value in scoped[column].dropna().unique())
    options = [all_label, *values]
    key = restore_widget("products", column, dataset_id, all_label, allowed=options)
    selected = st.selectbox(label, options, key=key)
    retain_widget("products", column, dataset_id)
    if selected == all_label:
        return None
    return str(selected)


def _analysis_controls(dataset_id: str) -> tuple[int, float]:
    limit_key = restore_widget("products", "limit", dataset_id, DEFAULT_LIMIT)
    threshold_key = restore_widget("products", "threshold", dataset_id, int(DEFAULT_THRESHOLD * 100))
    columns = st.columns(2)
    with columns[0]:
        limit = int(st.number_input("Products to show", min_value=1, max_value=50, step=1, key=limit_key))
    with columns[1]:
        percent = int(st.slider("Sales concentration threshold", min_value=50, max_value=95, step=5, key=threshold_key))
    retain_widget("products", "limit", dataset_id)
    retain_widget("products", "threshold", dataset_id)
    return limit, percent / 100


def _section(
    title: str,
    note: str | None,
    charts: tuple[ChartSeries | None, ...],
    table: pd.DataFrame,
    missing: str,
) -> None:
    st.markdown(f"**{title}**")
    available = tuple(chart for chart in charts if chart is not None)
    if not available and table.empty:
        st.info(missing)
        return
    if note:
        st.caption(note)
    for left, right in _pairs(available):
        columns = st.columns(2)
        with columns[0]:
            render_series_chart(left)
        if right is not None:
            with columns[1]:
                render_series_chart(right)
    render_data_table(table, empty_message=f"No rows are available for {title.lower()}.")


def _pairs(items: tuple[ChartSeries, ...]) -> list[tuple[ChartSeries, ChartSeries | None]]:
    rows: list[tuple[ChartSeries, ChartSeries | None]] = []
    for index in range(0, len(items), 2):
        right = items[index + 1] if index + 1 < len(items) else None
        rows.append((items[index], right))
    return rows


def _empty_state() -> None:
    with st.container(border=True):
        st.markdown("**No active dataset**")
        st.write(
            "Upload a CSV or Excel export and validate it. Product analytics uses that canonical table "
            "for this session and does not write the file to disk."
        )
        st.button("Open Data Upload", type="primary", on_click=_open_data_upload)


def _unavailable(reason: str) -> None:
    with st.container(border=True):
        st.markdown("**Product analytics is unavailable**")
        st.markdown("Product analytics needs sales and one of product_id, product_name, or category.")
        st.markdown(reason)


def _open_data_upload() -> None:
    """Open the session upload screen. No dataset is invented."""
    st.session_state["show_retailer_upload"] = True


if __name__ == "__main__":
    render_as_standalone(render)
