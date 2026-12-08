"""Table display."""

from __future__ import annotations

import pandas as pd
import streamlit as st

_ROW_DISPLAY_LIMIT = 100


def render_data_table(frame: pd.DataFrame, *, empty_message: str, limit: int = _ROW_DISPLAY_LIMIT) -> None:
    """Render a table, or a short message when it has no rows."""
    if frame.empty:
        st.info(empty_message)
        return
    visible = min(len(frame), limit)
    st.caption(f"Showing {visible} of {len(frame)} rows.")
    st.dataframe(frame.head(limit), width="stretch", hide_index=True)
