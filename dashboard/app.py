"""Retail Analytics workspace.

Launch from the project root:

    streamlit run dashboard/app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

from dashboard.canonical_loader import publish_canonical_dataset
from dashboard.layout import inject_theme, render_sidebar
from dashboard.pages import render_section
from dashboard.state import get_active_dataset


def main() -> None:
    """Open the seven sections on this session's one active dataset.

    A new session starts on Sample Superstore. An accepted retailer upload
    replaces that table in memory until the session restores the sample.
    """
    st.set_page_config(
        page_title="Retail Analytics",
        page_icon="RA",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_theme()
    problem = publish_canonical_dataset()
    section = render_sidebar()
    if problem and get_active_dataset() is None:
        st.error(problem)
        return
    if st.session_state.get("show_retailer_upload"):
        if st.button("Back to the seven sections"):
            st.session_state["show_retailer_upload"] = False
            st.rerun()
        from dashboard.upload_page import render_upload_page

        render_upload_page()
        return
    render_section(section)


if __name__ == "__main__":
    main()
