"""Shared shell for the Retail Analytics workspace."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from dashboard.components.header import render_heading
from dashboard.components.sidebar import PUBLIC_NAVIGATION, render_sidebar

__all__ = ["PUBLIC_NAVIGATION", "inject_theme", "render_heading", "render_sidebar"]


def inject_theme() -> None:
    """Apply the enterprise light theme."""
    css = Path(__file__).with_name("theme.css").read_text(encoding="utf-8")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)
