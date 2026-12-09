"""Calculated readings for the public pages."""

from __future__ import annotations

import html

import streamlit as st

from src.analytics.explanations import Explanation


def render_insight(text: str | None) -> None:
    """Render a short observation calculated for the current filters."""
    if not text:
        return
    st.markdown(f'<p class="insight">{html.escape(text)}</p>', unsafe_allow_html=True)


def render_explanation(explanation: Explanation | None) -> None:
    """Render the three explanatory readings for the current filters."""
    if explanation is None or explanation.empty:
        return
    _reading("What happened?", explanation.facts)
    _reading("What does it mean?", explanation.meanings)
    _reading("What should the business investigate?", explanation.investigations)


def render_page_reading(explanation: Explanation | None, legacy: str | None = None) -> None:
    """Render the explanatory readings, or the short observation when they are empty."""
    if explanation is not None and not explanation.empty:
        render_explanation(explanation)
        return
    render_insight(legacy)


def _reading(title: str, lines: tuple[str, ...]) -> None:
    if not lines:
        return
    items = "".join(f"<li>{html.escape(line)}</li>" for line in lines)
    st.markdown(
        (
            '<div class="insight">'
            f'<p class="reading-title">{html.escape(title)}</p>'
            f"<ul>{items}</ul>"
            "</div>"
        ),
        unsafe_allow_html=True,
    )
