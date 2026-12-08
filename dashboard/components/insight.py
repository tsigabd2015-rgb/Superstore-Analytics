"""One-sentence business insight used by the public pages."""

from __future__ import annotations

import html

import streamlit as st


def render_insight(text: str | None) -> None:
    """Render a short observation calculated for the current filters."""
    if not text:
        return
    st.markdown(f'<p class="insight">{html.escape(text)}</p>', unsafe_allow_html=True)
