"""Workspace settings placeholder."""

from __future__ import annotations

import streamlit as st

from dashboard.components.header import render_heading


def render() -> None:
    """Render the settings placeholder."""
    render_heading(
        "Workspace",
        "Settings",
        "Workspace preferences and retailer defaults will be configured here.",
    )
    with st.container(border=True):
        st.markdown("**Workspace preferences**")
        st.write("Settings are not editable yet. This workspace does not ask for an account.")


if __name__ == "__main__":
    from dashboard.page_support import render_as_standalone

    render_as_standalone(render)
