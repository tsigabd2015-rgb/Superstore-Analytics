"""Filter controls.

``render_filter_bar`` is the placeholder used by pages that do not filter yet.
``render_order_date_filter`` applies only where a page calls it. A page that
passes ``shared=True`` uses one order-date range with every other page that
does the same. Pages that keep their own namespace stay independent.
"""

from __future__ import annotations

import hashlib
from datetime import date

import streamlit as st

SHARED_ORDER_DATE_NAMESPACE = "shared_order_dates"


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
    shared: bool = False,
) -> tuple[date, date] | None:
    """Return the selected order-date range, inclusive of both ends.

    A dataset with one order date uses that date and cannot be widened.
    The default range is the earliest and latest recorded order dates.
    An unfinished selection returns ``None``. A start after the end, or a
    date outside the recorded bounds, is rejected.

    Args:
        earliest: First recorded order date.
        latest: Last recorded order date.
        dataset_id: Active dataset identity. A new dataset starts at its own bounds.
        namespace: Widget namespace for a page that keeps its own range.
        shared: When true, this page uses ``SHARED_ORDER_DATE_NAMESPACE``.
            Other pages pass the same flag to share that range.
    """
    if shared:
        namespace = SHARED_ORDER_DATE_NAMESPACE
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
    st.button(
        "Reset to full date range",
        on_click=_reset_order_dates,
        args=(key, earliest, latest),
        key=f"{key}_reset",
    )
    status, resolved = interpret_order_date_selection(picked, earliest=earliest, latest=latest)
    if status == "incomplete":
        st.info("Select both the start date and the end date.")
        return None
    if status == "reversed":
        st.error("The end date is before the start date.")
        return None
    if status == "outside":
        st.error("Choose dates inside the recorded order dates.")
        return None
    return resolved


def _reset_order_dates(key: str, earliest: date, latest: date) -> None:
    """Restore the recorded order-date bounds on the next run."""
    full_range = (earliest, latest)
    st.session_state[key] = full_range
    st.session_state[f"kept::{key}"] = full_range


def interpret_order_date_selection(
    picked: object,
    *,
    earliest: date,
    latest: date,
) -> tuple[str, tuple[date, date] | None]:
    """Classify a date-input value against the recorded order dates.

    Returns:
        ``("ok", range)`` when both dates are present, ordered, and inside the
        recorded bounds. ``("incomplete", None)`` when a start or end is missing.
        ``("reversed", None)`` when the start is after the end.
        ``("outside", None)`` when either date is outside the recorded bounds.
    """
    if isinstance(picked, (tuple, list)):
        if len(picked) != 2 or any(item is None for item in picked):
            return "incomplete", None
        start, end = picked
    elif isinstance(picked, date):
        start = end = picked
    else:
        return "incomplete", None
    if not isinstance(start, date) or not isinstance(end, date):
        return "incomplete", None
    if start < earliest or end > latest:
        return "outside", None
    if start > end:
        return "reversed", None
    return "ok", (start, end)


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
