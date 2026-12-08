"""In-session dataset status.

A saved catalog is not part of this release. The page describes the one
active dataset and does not write it to disk.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from dashboard.components.export import render_export_controls
from dashboard.components.header import render_heading
from dashboard.components.kpi import render_kpis
from dashboard.components.tables import render_data_table
from dashboard.page_support import ANALYSIS_PAGES, analysis_labels, render_as_standalone
from dashboard.state import get_active_dataset


def render() -> None:
    """Render the active dataset summary."""
    render_heading(
        "Data",
        "Data Management",
        "The active dataset is the validated canonical table for this session.",
    )
    dataset = get_active_dataset()
    with st.container(border=True):
        st.markdown("**Dataset catalog**")
        st.write(
            "A saved dataset catalog is not available yet. This session keeps one active dataset "
            "and does not write the upload to disk."
        )
    if dataset is None:
        st.info("Validate a dataset in Data Upload to make it active.")
        render_export_controls()
        return
    ready = tuple(item.name for item in dataset.capabilities if item.available and item.name in ANALYSIS_PAGES)
    render_kpis(
        (
            ("Source", dataset.source_name),
            ("Rows", f"{dataset.row_count:,}"),
            ("Columns", str(dataset.column_count)),
            ("Ready analyses", f"{len(ready)} of {len(ANALYSIS_PAGES)}"),
        )
    )
    st.caption("Ready for this dataset: " + analysis_labels(ready) + ".")
    with st.container(border=True):
        st.markdown("**Canonical fields**")
        render_data_table(
            pd.DataFrame({"Field": list(dataset.columns)}),
            empty_message="The active dataset has no columns.",
        )
    render_export_controls()


if __name__ == "__main__":
    render_as_standalone(render)
