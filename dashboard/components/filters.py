"""Filter controls.

``render_filter_bar`` is the placeholder used by pages that do not filter yet.
``render_order_date_filter`` applies only where a page calls it. Each page
passes its own namespace, so a date range on one page does not change another.
"""

from __future__ import annotations

import hashlib
from datetime import date

import streamlit as st


def render_filter_bar(*, dataset_ready: bool) -> None:
    """Render the filter container for a page that does not filter yet."""
    with st.container(border=True):
        st.markdown("**Filters**")
        if dataset_ready:
            st.caption("Filter controls will be connected with the analysis view. No filter is applied yet.")
        else:
            st.caption("Validate a dataset in Data Upload before using filters.")


def render_order_date_filter(
    *,
    earliest: date,
    latest: date,
    dataset_id: str,
    namespace: str = "overview",
) -> tuple[date, date] | None:
    """Return the selected order-date range, inclusive of both ends.

    A dataset with one order date uses that date and cannot be widened.
    An unfinished range selection returns ``None``.
    """
    if earliest > latest:
        st.error("The order dates in this dataset are not in a usable order.")
        return None
    if earliest == latest:
        st.date_input(
            "Order date",
            value=earliest,
            min_value=earliest,
            max_value=latest,
            disabled=True,
            key=dataset_widget_key(namespace, "order_date", dataset_id),
        )
        st.caption(f"Selected order date: {earliest:%d %b %Y}. This dataset has one order date.")
        return earliest, earliest
    key = restore_widget(namespace, "order_dates", dataset_id, (earliest, latest))
    picked = st.date_input(
        "Order date range",
        min_value=earliest,
        max_value=latest,
        key=key,
        help="KPIs and charts use lines whose order date falls in this range.",
    )
    retain_widget(namespace, "order_dates", dataset_id)
    if isinstance(picked, (tuple, list)):
        if len(picked) != 2:
            st.info("Select both the start date and the end date.")
            return None
        start, end = picked
    else:
        start = end = picked
    if start > end:
        st.error("The end date is before the start date.")
        return None
    return start, end


def dataset_widget_key(namespace: str, prefix: str, dataset_id: str) -> str:
    """Return a short widget key that still changes with the active dataset.

    The dataset id includes the file and the full column mapping. Using it
    directly makes a widget id long enough that a new selection is not applied.
    The namespace keeps one page's filter from changing another page.
    """
    digest = hashlib.sha256(dataset_id.encode("utf-8")).hexdigest()[:16]
    return f"{namespace}_{prefix}_{digest}"


def restore_widget(
    namespace: str,
    prefix: str,
    dataset_id: str,
    default: object,
    allowed: object | None = None,
) -> str:
    """Restore a page filter after navigation.

    Streamlit drops a widget key when that control is not on the current page.
    The remembered value is stored separately, so the filter returns with the
    same dataset and starts again when the dataset identity changes.
    """
    key = dataset_widget_key(namespace, prefix, dataset_id)
    if key not in st.session_state:
        remembered = st.session_state.get(f"kept::{key}", default)
        if allowed is not None and remembered not in allowed:
            remembered = default
        st.session_state[key] = remembered
    elif allowed is not None and st.session_state.get(key) not in allowed:
        st.session_state[key] = default
    return key


def retain_widget(namespace: str, prefix: str, dataset_id: str) -> None:
    """Copy the current widget value into navigation-safe session state."""
    key = dataset_widget_key(namespace, prefix, dataset_id)
    if key in st.session_state:
        st.session_state[f"kept::{key}"] = st.session_state[key]


def overview_widget_key(prefix: str, dataset_id: str) -> str:
    """Return the Executive Overview widget key for one dataset."""
    return dataset_widget_key("overview", prefix, dataset_id)
