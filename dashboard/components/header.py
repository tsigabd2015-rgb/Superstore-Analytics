"""Page title block."""

from __future__ import annotations

import streamlit as st


def render_heading(eyebrow: str, title: str, intro: str) -> None:
    """Render the page title block."""
    st.markdown(f'<p class="eyebrow">{eyebrow}</p>', unsafe_allow_html=True)
    st.markdown(f'<h1 class="page-title">{title}</h1>', unsafe_allow_html=True)
    st.markdown(f'<p class="page-intro">{intro}</p>', unsafe_allow_html=True)
