"""Export actions.

``render_export_controls`` is the placeholder for pages that do not export yet.
``render_csv_downloads`` serves CSV text the caller already built. It does not
write the canonical dataset to disk.
"""

from __future__ import annotations

from collections.abc import Sequence

import streamlit as st


def render_export_controls() -> None:
    """Render the export card without writing a file."""
    with st.container(border=True):
        st.markdown("**Export**")
        st.caption("Export stays off until you choose it. This session does not write the upload to disk.")


def render_csv_downloads(
    files: Sequence[tuple[str, str, str]],
    *,
    caption: str | None = None,
) -> None:
    """Offer one download button for each label, file name, and CSV payload.

    The payload stays in the browser download. Nothing is written on the server.
    """
    if not files:
        return
    with st.container(border=True):
        st.markdown("**Export**")
        st.caption(
            caption
            or (
                "Download the figures shown for the selected order dates. "
                "The canonical dataset stays in this session and is not written to disk."
            )
        )
        columns = st.columns(len(files))
        for column, (label, filename, payload) in zip(columns, files, strict=True):
            column.download_button(label, data=payload, file_name=filename, mime="text/csv")
