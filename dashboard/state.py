"""Session dataset for the dashboard.

One browser session holds one active table: the Sample Superstore dataset or
one accepted retailer upload. The table lives in ``st.session_state``. Nothing
here writes an upload to disk or places it in a process-wide cache.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import pandas as pd
import streamlit as st

from src.analytics.capabilities import Capability, detect_capabilities
from src.data.quality import STATUS_BLOCKED, validate_retail_quality

ACTIVE_DATASET_KEY = "active_dataset"
ANALYTICS_CACHE_KEY = "analytics_cache"
PENDING_PUBLICATION_KEY = "pending_retail_publication"
DATASET_KIND_KEY = "dataset_kind"
DATASET_KIND_SAMPLE = "sample"
DATASET_KIND_RETAILER = "retailer"
_VIEW_KEY_PREFIXES = (
    "kept::",
    "shared_order_dates_",
    "overview_",
    "sales_",
    "products_",
    "customers_",
    "regions_",
    "discounts_",
    "shipping_",
)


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
    kind: str = DATASET_KIND_SAMPLE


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
        kind=DATASET_KIND_RETAILER,
    )
    st.session_state[DATASET_KIND_KEY] = DATASET_KIND_RETAILER
    clear_dataset_view()


@dataclass(frozen=True)
class PendingPublication:
    """Accepted upload staged in this session before it becomes active."""

    source_name: str
    row_count: int
    frame: pd.DataFrame
    warnings_accepted: bool
    status: str


def stage_pending_publication(
    *,
    source_name: str,
    frame: pd.DataFrame,
    warnings_accepted: bool,
    status: str,
) -> PendingPublication:
    """Remember one accepted upload. Activation is a separate step."""
    pending = PendingPublication(
        source_name=source_name,
        row_count=len(frame),
        frame=frame.copy(),
        warnings_accepted=warnings_accepted,
        status=status,
    )
    st.session_state[PENDING_PUBLICATION_KEY] = pending
    return pending


def get_pending_publication() -> PendingPublication | None:
    """Return the staged upload, if the user has confirmed one in this session."""
    pending = st.session_state.get(PENDING_PUBLICATION_KEY)
    if isinstance(pending, PendingPublication):
        return pending
    return None


class DatasetActivationError(Exception):
    """The staged upload cannot become the active dataset."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


def activate_pending_publication() -> ActiveDataset:
    """Make one staged upload the active dataset for this browser session.

    The canonical frame is checked again with ``validate_retail_quality``
    before it replaces the session table. The stored status is not trusted on
    its own. Blocking errors stop activation. Warnings still require
    ``warnings_accepted``. Informational notices do not. Rows are not dropped.
    This replaces the session's active dataset only. The Sample Superstore
    files are not opened for writing, and the upload is not placed in a shared
    cache.

    Raises:
        DatasetActivationError: Nothing acceptable is staged.
    """
    pending = get_pending_publication()
    if pending is None:
        raise DatasetActivationError("Validate and accept a dataset before publishing it.")
    frame = pending.frame.copy()
    checked = validate_retail_quality(frame, {str(name): str(name) for name in frame.columns})
    if checked.status == STATUS_BLOCKED or checked.canonical_frame is None:
        raise DatasetActivationError("Blocking errors prevent this dataset from becoming active.")
    if len(checked.canonical_frame) != len(frame):
        raise DatasetActivationError("Blocking errors prevent this dataset from becoming active.")
    accepted = checked.with_warning_acceptance(pending.warnings_accepted)
    if not accepted.publishable:
        raise DatasetActivationError("Warnings must be accepted before this dataset can become active.")
    digest = hashlib.sha256(frame.to_csv(index=False).encode("utf-8")).hexdigest()
    dataset = ActiveDataset(
        dataset_id=dataset_id(
            digest,
            None,
            None,
            tuple((str(name), str(name)) for name in frame.columns),
            len(frame),
        ),
        source_name=_display_filename(pending.source_name),
        row_count=len(frame),
        column_count=int(frame.shape[1]),
        columns=tuple(str(name) for name in frame.columns),
        frame=frame,
        capabilities=detect_capabilities(frame),
        kind=DATASET_KIND_RETAILER,
    )
    st.session_state[ACTIVE_DATASET_KEY] = dataset
    st.session_state[DATASET_KIND_KEY] = DATASET_KIND_RETAILER
    clear_dataset_view()
    return dataset


def restore_sample_dataset(path: Path | None = None) -> str:
    """Drop the staged upload and make Sample Superstore the active dataset.

    The cleaned sample file is read and copied into this session. Uploaded
    rows are not written back to that file.

    Returns:
        A message for the screen that requested the restore.
    """
    from dashboard.canonical_loader import (
        CanonicalDatasetError,
        default_cleaned_path,
        load_canonical_dataset,
    )

    st.session_state[PENDING_PUBLICATION_KEY] = None
    selected = path if path is not None else default_cleaned_path()
    try:
        loaded = load_canonical_dataset(selected)
    except CanonicalDatasetError as exc:
        st.session_state[ACTIVE_DATASET_KEY] = None
        st.session_state[DATASET_KIND_KEY] = DATASET_KIND_SAMPLE
        clear_dataset_view()
        return exc.message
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
    st.session_state["_canonical_source"] = str(selected)
    clear_dataset_view()
    return (
        "Sample Superstore is the active dataset again. "
        "The upload was removed from this session and was not written to disk."
    )


def cancel_pending_publication() -> str:
    """Drop the staged upload without changing the active dataset.

    Returns:
        A message for the upload screen. No file is written or deleted.
    """
    st.session_state[PENDING_PUBLICATION_KEY] = None
    return "The staged upload was discarded. The active dataset for this session was left as it is."


@dataclass(frozen=True)
class DatasetSummary:
    """Facts safe to show beside the seven sections. No source rows are included."""

    title: str
    dataset_name: str
    row_count: int
    column_count: int
    date_range: str
    dataset_type: str

    def lines(self) -> tuple[str, ...]:
        """Return the indicator lines in display order."""
        return (
            self.title,
            f"Dataset name: {self.dataset_name}",
            f"Rows: {self.row_count:,}",
            f"Columns: {self.column_count:,}",
            f"Date range: {self.date_range}",
            f"Type: {self.dataset_type}",
        )


def describe_active_dataset(dataset: ActiveDataset) -> DatasetSummary:
    """Describe the active dataset without copying source values into the label."""
    if dataset.kind == DATASET_KIND_RETAILER:
        name = _display_filename(dataset.source_name)
        title = f"Active dataset: Retailer upload — {name}"
        dataset_type = "Retailer upload"
    else:
        name = "Sample Superstore"
        title = "Active dataset: Sample Superstore"
        dataset_type = "Sample Superstore"
    span = _order_span(dataset.frame)
    if span is None:
        date_range = "Not available"
    else:
        start, end = span
        date_range = f"{start:%d %b %Y} – {end:%d %b %Y}"
    return DatasetSummary(
        title=title,
        dataset_name=name,
        row_count=dataset.row_count,
        column_count=dataset.column_count,
        date_range=date_range,
        dataset_type=dataset_type,
    )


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


def clear_dataset_view() -> None:
    """Drop cached results and filters so the next dataset starts clean."""
    st.session_state[ANALYTICS_CACHE_KEY] = {}
    for key in list(st.session_state.keys()):
        if str(key).startswith(_VIEW_KEY_PREFIXES):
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


def _display_filename(name: str) -> str:
    """Return a file name safe to show. Directory text is removed."""
    base = Path(str(name)).name.strip()
    if not base or base in {".", ".."}:
        return "Retailer upload"
    if len(base) > 80:
        return base[:77] + "..."
    return base


def _order_span(frame: pd.DataFrame) -> tuple[date, date] | None:
    """Return the earliest and latest order dates, when that column exists."""
    if "order_date" not in frame.columns:
        return None
    observed = pd.to_datetime(frame["order_date"], errors="coerce").dropna()
    if observed.empty:
        return None
    return observed.min().date(), observed.max().date()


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
