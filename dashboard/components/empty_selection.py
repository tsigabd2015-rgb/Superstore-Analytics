"""Shared notice when the selected order dates contain no lines."""

from __future__ import annotations

from collections.abc import Iterable

import streamlit as st

DATE_EMPTY_NOTE = "No order lines fall in the selected dates."
FILTER_EMPTY_NOTE = "No order lines match the selected filters."
EMPTY_DATE_MESSAGE = (
    "No order lines fall within the selected dates. "
    "Historical analysis and comparisons are unavailable for this selection."
)


def note_for_empty_selection(frame, scoped, start, end) -> str | None:
    """Choose the empty-date note, or the filtered-selection note."""
    from dashboard.overview_data import slice_by_order_date

    dates_empty = (
        start is not None
        and end is not None
        and "order_date" in getattr(frame, "columns", ())
        and slice_by_order_date(frame, start, end).empty
    )
    return selection_note(dates_empty=dates_empty, selection_empty=bool(getattr(scoped, "empty", False)))


def selection_note(*, dates_empty: bool, selection_empty: bool) -> str | None:
    """Return the note for an empty date window, or for an empty filtered selection."""
    if dates_empty:
        return DATE_EMPTY_NOTE
    if selection_empty:
        return FILTER_EMPTY_NOTE
    return None


def date_selection_is_empty(notes: Iterable[str]) -> bool:
    """Return whether the notes say the selected dates contain no order lines."""
    return any(DATE_EMPTY_NOTE in note for note in notes)


def render_empty_date_notice(notes: Iterable[str]) -> bool:
    """Show the shared empty-date notice and report whether it applied."""
    if not date_selection_is_empty(notes):
        return False
    st.info(EMPTY_DATE_MESSAGE)
    return True
