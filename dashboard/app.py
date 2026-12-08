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


def main() -> None:
    """Start the public dashboard on the canonical Sample Superstore table."""
    st.set_page_config(
        page_title="Retail Analytics",
        page_icon="RA",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_theme()
    problem = publish_canonical_dataset()
    section = render_sidebar()
    if problem:
        st.error(problem)
        return
    render_section(section)


if __name__ == "__main__":
    main()
