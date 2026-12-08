"""Persistent workspace navigation."""

from __future__ import annotations

import streamlit as st

from dashboard.state import get_active_dataset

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
            <div class="brand-tag">Sample Superstore</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    pages = PUBLIC_NAVIGATION
    selected = st.sidebar.radio("Sections", pages, key="nav", label_visibility="collapsed")
    if selected not in pages:
        selected = pages[0]
    dataset = get_active_dataset()
    if dataset is None:
        status = "Sample Superstore dataset is unavailable"
    else:
        status = f"Sample Superstore · {dataset.row_count:,} order lines"
    st.sidebar.markdown(
        f'<p class="sidebar-note">{status}</p>',
        unsafe_allow_html=True,
    )
    return str(selected)
