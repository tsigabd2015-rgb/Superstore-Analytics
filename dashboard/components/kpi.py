"""Summary metrics for a page."""

from __future__ import annotations

from collections.abc import Sequence

import streamlit as st


def render_kpis(items: Sequence[tuple[str, str]]) -> None:
    """Render one metric for each label and value."""
    if not items:
        return
    columns = st.columns(len(items))
    for column, (label, value) in zip(columns, items, strict=True):
        column.metric(label, value)


def render_kpi_cards(items: Sequence[tuple[str, str, str | None]]) -> None:
    """Render executive metrics in white cards.

    Each item is a label, a display value, and an optional explanation.
    ``Unavailable`` is the value when the measure cannot be calculated.
    """
    rows = [items[index : index + 3] for index in range(0, len(items), 3)]
    for row in rows:
        columns = st.columns(3)
        for column, (label, value, note) in zip(columns, row, strict=False):
            with column, st.container(border=True):
                st.metric(label, value)
                if note:
                    st.caption(note)
