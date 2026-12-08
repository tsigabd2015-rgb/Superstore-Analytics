"""Shared page bodies for sections that do not draw analysis charts yet."""

from __future__ import annotations

import streamlit as st

from dashboard.components.charts import render_chart_slot
from dashboard.components.export import render_export_controls
from dashboard.components.filters import render_filter_bar
from dashboard.components.header import render_heading
from dashboard.state import capability_for, get_active_dataset

ANALYSIS_PAGES = ("sales", "product", "customer", "regional", "discount", "shipping")


def analysis_labels(names: tuple[str, ...]) -> str:
    """Return the display names of the analysis pages a dataset can run."""
    labels = {
        "sales": "Sales",
        "product": "Products",
        "customer": "Customers",
        "regional": "Regions",
        "discount": "Discounts",
        "shipping": "Shipping",
    }
    ready = [labels[name] for name in ANALYSIS_PAGES if name in names]
    return ", ".join(ready) if ready else "None"


def render_analysis_page(
    *,
    eyebrow: str,
    title: str,
    intro: str,
    capability: str,
    engine: str,
) -> None:
    """Render a page that will later call one analytics engine."""
    render_heading(eyebrow, title, intro)
    dataset = get_active_dataset()
    render_filter_bar(dataset_ready=dataset is not None)
    chart_note = f"Charts are not shown on this page yet. Results will come from {engine}."
    if dataset is None:
        _missing_dataset()
        render_chart_slot(title, chart_note)
        render_export_controls()
        return
    found = capability_for(dataset, capability)
    with st.container(border=True):
        if found is not None and found.available:
            st.markdown("**Engine ready**")
            st.write(found.reason)
            st.write(
                "This view will use that engine and will not recalculate those measures in the dashboard."
            )
        else:
            st.markdown("**This dataset does not support this analysis yet**")
            st.write(found.reason if found is not None else "The capability rule is unavailable.")
    render_chart_slot(title, chart_note)
    render_export_controls()


def render_as_standalone(page: object) -> None:
    """Draw one page when Streamlit executes its file directly.

    The workspace normally imports ``render`` from ``app.py``. A direct page
    run still receives the theme so the hidden Streamlit page list cannot
    show an unstyled screen.
    """
    import streamlit as st

    from dashboard.layout import inject_theme

    st.set_page_config(page_title="Retail Analytics", page_icon="RA", layout="wide")
    inject_theme()
    page()  # type: ignore[operator]


def _missing_dataset() -> None:
    with st.container(border=True):
        st.markdown("**No active dataset**")
        st.write(
            "Validate a dataset in Data Upload. The canonical table stays in this session "
            "and is not written to disk."
        )
