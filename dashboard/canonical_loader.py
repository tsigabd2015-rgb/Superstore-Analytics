"""Load the canonical Sample Superstore table for the public dashboard.

The cleaned CSV is read and validated. This module does not write the file
and does not calculate sales, profit, or other business metrics.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd
import streamlit as st

from dashboard.state import (
    ACTIVE_DATASET_KEY,
    ANALYTICS_CACHE_KEY,
    DATASET_KIND_KEY,
    DATASET_KIND_RETAILER,
    DATASET_KIND_SAMPLE,
    ActiveDataset,
    clear_remembered_filters,
    dataset_id,
)
from src.analytics.capabilities import detect_capabilities
from src.data.schema import REQUIRED_FIELDS, suggest_column_mapping, validate_upload

CLEANED_DATASET = Path("data") / "processed" / "superstore_cleaned.csv"
_SOURCE_NAME = "superstore_cleaned.csv"


class CanonicalDatasetError(Exception):
    """The public dataset cannot be shown. ``message`` is safe to display."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


def default_cleaned_path() -> Path:
    """Return the cleaned Sample Superstore table beside this project."""
    return Path(__file__).resolve().parents[1] / CLEANED_DATASET


def load_canonical_dataset(path: Path) -> ActiveDataset:
    """Validate one cleaned CSV and return the canonical session dataset.

    Args:
        path: Cleaned table. The file is read and left unchanged.

    Returns:
        The validated canonical table.

    Raises:
        CanonicalDatasetError: The file is missing, empty, or fails schema validation.
    """
    if not path.is_file():
        raise CanonicalDatasetError(
            "The Sample Superstore dataset is not available. The cleaned table could not be found."
        )
    try:
        raw = path.read_bytes()
        frame = pd.read_csv(path, dtype=str)
    except pd.errors.EmptyDataError as exc:
        raise CanonicalDatasetError("The Sample Superstore dataset has no order lines to analyse.") from exc
    except (OSError, UnicodeError, pd.errors.ParserError) as exc:
        raise CanonicalDatasetError("The Sample Superstore dataset could not be read.") from exc
    if frame.empty:
        raise CanonicalDatasetError("The Sample Superstore dataset has no order lines to analyse.")
    suggestion = suggest_column_mapping(list(frame.columns))
    if suggestion.ambiguous:
        detail = " ".join(item.message for item in suggestion.ambiguous)
        raise CanonicalDatasetError(
            "The Sample Superstore dataset does not match the expected columns. " + detail
        )
    mapping = {item.source_column: item.canonical_field for item in suggestion.accepted}
    missing = [name for name in REQUIRED_FIELDS if name not in mapping.values()]
    if missing:
        raise CanonicalDatasetError(
            "The Sample Superstore dataset is missing required fields: " + ", ".join(missing) + "."
        )
    validation = validate_upload(frame, mapping)
    if not validation.ok or validation.canonical_frame is None:
        detail = " ".join(item.message for item in validation.messages if item.level == "error")
        raise CanonicalDatasetError(
            "The Sample Superstore dataset could not be validated. " + detail
        )
    canonical = validation.canonical_frame
    if canonical.empty:
        raise CanonicalDatasetError("The Sample Superstore dataset has no order lines to analyse.")
    columns = tuple(str(name) for name in canonical.columns)
    return ActiveDataset(
        dataset_id=dataset_id(
            hashlib.sha256(raw).hexdigest(),
            None,
            None,
            tuple((name, name) for name in columns),
            len(canonical),
        ),
        source_name=_SOURCE_NAME,
        row_count=len(canonical),
        column_count=len(columns),
        columns=columns,
        frame=canonical.copy(),
        capabilities=detect_capabilities(canonical),
        kind=DATASET_KIND_SAMPLE,
    )


@st.cache_data(show_spinner=False)
def _cached_canonical_dataset(path_text: str) -> ActiveDataset:
    """Read the cleaned table once for this Streamlit process."""
    return load_canonical_dataset(Path(path_text))


def publish_canonical_dataset(path: Path | None = None) -> str | None:
    """Store the canonical table in the current session.

    A later rerun in the same session keeps the table and the analytics cache.
    A missing or invalid file clears that table and returns a message for the page.

    Args:
        path: Cleaned CSV. The project table is used when this is omitted.

    Returns:
        A user-facing error message, or ``None`` when the dataset is ready.
    """
    selected = path if path is not None else default_cleaned_path()
    source_key = str(selected)
    current = st.session_state.get(ACTIVE_DATASET_KEY)
    if (
        st.session_state.get(DATASET_KIND_KEY) == DATASET_KIND_RETAILER
        and isinstance(current, ActiveDataset)
    ):
        return None
    if (
        st.session_state.get("_canonical_source") == source_key
        and isinstance(current, ActiveDataset)
    ):
        return None
    try:
        loaded = _cached_canonical_dataset(source_key)
    except CanonicalDatasetError as exc:
        st.session_state[ACTIVE_DATASET_KEY] = None
        st.session_state[ANALYTICS_CACHE_KEY] = {}
        st.session_state["_canonical_source"] = None
        clear_remembered_filters()
        return exc.message
    current = st.session_state.get(ACTIVE_DATASET_KEY)
    if not isinstance(current, ActiveDataset) or current.dataset_id != loaded.dataset_id:
        st.session_state[ACTIVE_DATASET_KEY] = ActiveDataset(
            dataset_id=loaded.dataset_id,
            source_name=loaded.source_name,
            row_count=loaded.row_count,
            column_count=loaded.column_count,
            columns=loaded.columns,
            frame=loaded.frame.copy(),
            capabilities=loaded.capabilities,
            kind=DATASET_KIND_SAMPLE,
        )
        st.session_state[DATASET_KIND_KEY] = DATASET_KIND_SAMPLE
        st.session_state[ANALYTICS_CACHE_KEY] = {}
        clear_remembered_filters()
    elif st.session_state.get(DATASET_KIND_KEY) != DATASET_KIND_RETAILER:
        st.session_state[DATASET_KIND_KEY] = DATASET_KIND_SAMPLE
    st.session_state["_canonical_source"] = source_key
    return None
