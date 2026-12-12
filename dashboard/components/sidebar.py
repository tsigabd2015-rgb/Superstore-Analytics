"""Persistent workspace navigation."""

from __future__ import annotations

import html

import streamlit as st

from dashboard.state import (
    DATASET_KIND_RETAILER,
    describe_active_dataset,
    get_active_dataset,
    restore_sample_dataset,
)

PUBLIC_NAVIGATION = (
    "Overview",
    "Sales",
    "Products",
    "Customers",
    "Regions",
    "Discounts",
    "Shipping",
)


def render_sidebar() -> str:
    """Render the navy navigation and return the selected section."""
    st.sidebar.markdown(
        """
        <div class="brand-block">
          <div class="brand-mark">RA</div>
          <div>
            <div class="brand-name">Retail Analytics</div>
            <div class="brand-tag">One dataset per session</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    pages = PUBLIC_NAVIGATION
    selected = st.sidebar.radio("Sections", pages, key="nav", label_visibility="collapsed")
    if selected not in pages:
        selected = pages[0]
    previous = st.session_state.get("_nav_seen")
    if previous is not None and previous != selected:
        st.session_state["show_retailer_upload"] = False
    st.session_state["_nav_seen"] = selected
    _render_dataset_indicator()
    if st.sidebar.button("Upload retailer data"):
        st.session_state["show_retailer_upload"] = True
        st.rerun()
    dataset = get_active_dataset()
    if dataset is not None and dataset.kind == DATASET_KIND_RETAILER:
        if st.sidebar.button("Restore Sample Superstore"):
            st.session_state["step_notice"] = restore_sample_dataset()
            st.session_state["show_retailer_upload"] = False
            st.rerun()
    return str(selected)


def _render_dataset_indicator() -> None:
    """Show which dataset this session is using, without source rows."""
    dataset = get_active_dataset()
    if dataset is None:
        lines = ("Active dataset: unavailable",)
    else:
        lines = describe_active_dataset(dataset).lines()
    body = "<br>".join(html.escape(line) for line in lines)
    st.sidebar.markdown(
        f'<p class="sidebar-note">{body}</p>',
        unsafe_allow_html=True,
    )
