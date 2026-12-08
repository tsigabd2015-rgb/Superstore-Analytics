"""Session dataset for the dashboard.

The active table is the canonical frame from the current validation report.
It lives in ``st.session_state`` for this server session only. Nothing here
writes an upload to disk. A future catalog can keep more than one dataset id
in the same session; this stage holds the single active dataset.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import pandas as pd
import streamlit as st

from src.analytics.capabilities import Capability, detect_capabilities

ACTIVE_DATASET_KEY = "active_dataset"
ANALYTICS_CACHE_KEY = "analytics_cache"


@dataclass(frozen=True)
class ActiveDataset:
    """The validated canonical table for the current session."""

    dataset_id: str
    source_name: str
    row_count: int
    column_count: int
    columns: tuple[str, ...]
    frame: pd.DataFrame
    capabilities: tuple[Capability, ...]


def dataset_id(
    content_hash: str | None,
    sheet: str | None,
    date_label: str | None,
    mapping: tuple[tuple[str, str | None], ...],
    valid_count: int,
) -> str:
    """Build the identity of one validated upload.

    ``content_hash`` is the SHA-256 of the uploaded file bytes. The same
    bytes and the same sheet, date format, mapping, and valid-row count keep
    one id, so cached analytics can be reused. A different file, mapping, or
    date format produces a different id.
    """
    pairs = ";".join(f"{source}->{field or ''}" for source, field in mapping)
    return "|".join(
        (
            content_hash or "",
            sheet or "",
            date_label or "",
            pairs,
            str(valid_count),
        )
    )


def sync_active_dataset() -> None:
    """Publish or clear the active dataset from the current validation report.

    The canonical frame is copied when the dataset id changes. Repeat calls
    with the same id keep the existing copy and the analytics cache. A missing
    or not-ready report clears both.
    """
    fingerprint = _current_fingerprint()
    current = st.session_state.get(ACTIVE_DATASET_KEY)
    current_id = None if current is None else current.dataset_id
    if fingerprint is None:
        if current is not None or st.session_state.get(ANALYTICS_CACHE_KEY):
            st.session_state[ACTIVE_DATASET_KEY] = None
            st.session_state[ANALYTICS_CACHE_KEY] = {}
            clear_remembered_filters()
        return
    if current_id == fingerprint:
        return
    clear_remembered_filters()
    report = st.session_state["validation_report"]
    frame = report.canonical_frame.copy()
    st.session_state[ACTIVE_DATASET_KEY] = ActiveDataset(
        dataset_id=fingerprint,
        source_name=str(st.session_state.get("file_name") or "Upload"),
        row_count=len(frame),
        column_count=len(frame.columns),
        columns=tuple(str(name) for name in frame.columns),
        frame=frame,
        capabilities=detect_capabilities(frame),
    )
    st.session_state[ANALYTICS_CACHE_KEY] = {}


def get_active_dataset() -> ActiveDataset | None:
    """Return the validated canonical table for this session, if one is ready."""
    dataset = st.session_state.get(ACTIVE_DATASET_KEY)
    if isinstance(dataset, ActiveDataset):
        return dataset
    return None


def clear_remembered_filters() -> None:
    """Drop page filters saved outside widget keys.

    Streamlit removes a widget key when its page is not on screen. Filters are
    copied under ``kept::`` so they survive navigation. A new or removed
    dataset drops those copies.
    """
    for key in list(st.session_state.keys()):
        if str(key).startswith("kept::"):
            del st.session_state[key]


def get_analytics_cache() -> dict[str, object]:
    """Return the cache of engine results for the active dataset.

    Pages in later stages store results here. ``sync_active_dataset`` replaces
    the cache when the validated table changes.
    """
    cache = st.session_state.get(ANALYTICS_CACHE_KEY)
    if not isinstance(cache, dict):
        cache = {}
        st.session_state[ANALYTICS_CACHE_KEY] = cache
    return cache


def capability_for(dataset: ActiveDataset, name: str) -> Capability | None:
    """Return one stored capability record."""
    return next((item for item in dataset.capabilities if item.name == name), None)


def _current_fingerprint() -> str | None:
    report = st.session_state.get("validation_report")
    if report is None or not getattr(report, "ready", False) or getattr(report, "canonical_frame", None) is None:
        return None
    assignments = tuple(st.session_state.get("assignments") or ())
    mapping = tuple((item.source_column, item.accepted_field) for item in assignments)
    sheet = st.session_state.get("selected_sheet")
    return dataset_id(
        _content_hash(),
        None if sheet is None else str(sheet),
        None if st.session_state.get("date_format_choice") is None else str(st.session_state.get("date_format_choice")),
        mapping,
        int(report.valid_count),
    )


def _content_hash() -> str:
    """Return the SHA-256 of the in-memory upload, without writing the file."""
    stored = st.session_state.get("file_hash")
    if isinstance(stored, str) and stored:
        return stored
    data = st.session_state.get("file_bytes")
    if not isinstance(data, (bytes, bytearray)) or not data:
        return ""
    digest = hashlib.sha256(bytes(data)).hexdigest()
    st.session_state["file_hash"] = digest
    return digest
