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

    A new session starts on Sample Superstore when that file loads. If it does
    not, the session starts with no dataset and the upload screen stays
    available. An accepted retailer upload replaces the active table in memory.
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
        _show_missing_sample(problem)
    if st.session_state.get("show_retailer_upload"):
        if st.button("Back to the seven sections"):
            st.session_state["show_retailer_upload"] = False
            st.rerun()
        from dashboard.upload_page import render_upload_page

        render_upload_page()
        return
    render_section(section)


def _show_missing_sample(problem: str) -> None:
    """Explain a missing sample without blocking the upload screen.

    The message is the loader's own text. No other file is put in its place.
    """
    st.error(problem)
    st.info(
        "No substitute dataset was loaded. "
        "Use Upload retailer data to open a CSV or Excel file for this session, "
        "for example data/demo/synthetic_retail_demo.csv, "
        "or place a cleaned table at data/processed/superstore_cleaned.csv."
    )


if __name__ == "__main__":
    main()
