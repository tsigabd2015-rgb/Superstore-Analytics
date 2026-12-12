"""Data Upload workflow.

Customer bytes live in ``st.session_state`` under ``file_bytes``. Mapping edits
reuse that table. The file is loaded again only when the file identity or the
selected worksheet changes.
"""

from __future__ import annotations

import hashlib
from io import BytesIO
from pathlib import Path

import pandas as pd
import streamlit as st

from dashboard.state import (
    DATASET_KIND_RETAILER,
    DatasetActivationError,
    activate_pending_publication,
    cancel_pending_publication,
    get_active_dataset,
    get_pending_publication,
    restore_sample_dataset,
    stage_pending_publication,
)
from src.data.file_loader import FileLoadError, list_worksheets, load_table
from src.data.quality import STATUS_BLOCKED, STATUS_REVIEW, Severity, export_validation_report
from src.data.schema import FieldRole, field_metadata
from src.data.upload_workflow import (
    DATE_FORMAT_OPTIONS,
    UNMAPPED_LABEL,
    ColumnAssignment,
    accepted_mapping,
    apply_assignment,
    canonical_field_names,
    interpreted_date_preview,
    prepare_upload,
    session_report_for,
    strptime_for_date_label,
)

STEPS = (
    "Upload",
    "Map",
    "Validate",
    "Preview",
    "Confirm",
)
VALIDATE_STEP = 3
_FIELD_DETAILS = {field.name: field for field in field_metadata()}
_ROW_DISPLAY_LIMIT = 100


def render_upload_page() -> None:
    """Render the five-step upload, mapping, and validation workflow."""
    _init_state()
    from dashboard.layout import render_heading

    render_heading(
        "Data",
        "Data Upload",
        "Upload a sales export, match its columns, review data-quality notes, and preview the result. The public dashboard is unchanged until a later phase.",
    )
    _render_stepper(int(st.session_state["upload_step"]))
    _render_source_card()
    if st.session_state.get("step_notice"):
        st.info(st.session_state["step_notice"])
    step = int(st.session_state["upload_step"])
    if step == 1:
        _render_upload_guidance()
    elif st.session_state.get("loaded") is None:
        st.warning("Upload a CSV or Excel file before continuing.")
    elif step == 2:
        _render_mapping()
    elif step == 3:
        _render_validation()
    elif step == 4:
        _render_preview()
    else:
        _render_confirm()
    _render_navigation()


def _init_state() -> None:
    defaults = {
        "upload_step": 1,
        "file_token": None,
        "file_hash": None,
        "file_bytes": None,
        "file_name": None,
        "sheet_names": (),
        "loaded": None,
        "assignments": (),
        "loaded_token": None,
        "validation_report": None,
        "quality_result": None,
        "load_error": None,
        "mapping_notice": None,
        "step_notice": None,
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def _render_stepper(step: int) -> None:
    items = []
    for index, label in enumerate(STEPS, start=1):
        state = "active" if index == step else "done" if index < step else ""
        items.append(f'<div class="step {state}"><span>{index}</span>{label}</div>')
    st.markdown(f'<div class="stepper">{"".join(items)}</div>', unsafe_allow_html=True)


def _render_source_card() -> None:
    with st.container(border=True):
        st.markdown("**Source file**")
        st.write(
            "CSV is supported. Excel .xlsx is supported when openpyxl is installed. "
            "Excel .xls needs xlrd 2.0.1 or newer and is not available in this environment."
        )
        uploaded = st.file_uploader(
            "Retail export",
            type=["csv", "xlsx", "xls"],
            key="customer_file",
            label_visibility="collapsed",
        )
        # The uploader is empty both when the user removes a file and when this
        # page is opened again after another section. Only the first case should
        # drop the session dataset. Leaving the page clears upload_widget_had_file.
        if uploaded is not None:
            _sync_file(uploaded)
        elif st.session_state.get("upload_widget_had_file") and st.session_state.get("file_bytes"):
            _clear_file_state()
        st.session_state["upload_widget_had_file"] = uploaded is not None
        if uploaded is None and st.session_state.get("file_bytes") and st.button("Remove file"):
            _clear_file_state()
            st.rerun()
        names = tuple(st.session_state.get("sheet_names") or ())
        if names:
            st.selectbox("Worksheet", names, key="selected_sheet")
        _ensure_loaded()
        if st.session_state.get("load_error"):
            st.error(st.session_state["load_error"])
        loaded = st.session_state.get("loaded")
        if loaded is not None:
            prepared = prepare_upload(loaded)
            preview = prepared.preview
            metric_columns = st.columns(6)
            metric_columns[0].metric("File", preview.source_name)
            metric_columns[1].metric("Format", preview.file_format.upper())
            metric_columns[2].metric("File size", _format_size(len(st.session_state.get("file_bytes") or b"")))
            metric_columns[3].metric("Rows", f"{preview.row_count:,}")
            metric_columns[4].metric("Columns", preview.column_count)
            metric_columns[5].metric("Worksheet", preview.sheet_name or "—")


def _render_upload_guidance() -> None:
    with st.container(border=True):
        st.markdown("**Accepted exports**")
        st.write(
            "Use one row per product line. The first row must name every column. "
            "The file stays in this browser session and is not written over the Sample Superstore data."
        )
    loaded = st.session_state.get("loaded")
    if loaded is None:
        return
    preview = prepare_upload(loaded).preview
    with st.container(border=True):
        st.markdown("**Original columns**")
        st.write(", ".join(item.name for item in preview.columns))
        st.caption(
            f"First {len(preview.sample)} of {preview.row_count:,} rows, using the file's own column names. "
            "Nothing has been renamed or removed."
        )
        st.dataframe(preview.sample, width="stretch")


def _render_preview() -> None:
    loaded = st.session_state["loaded"]
    quality = st.session_state.get("quality_result")
    preview = prepare_upload(loaded).preview
    st.caption(
        "The original table is the uploaded file. The canonical table is a transformed copy used for review. "
        "Original cell text is still available in the validation report."
    )
    with st.container(border=True):
        st.markdown("**Original uploaded data**")
        st.dataframe(loaded.frame.head(_ROW_DISPLAY_LIMIT), width="stretch")
    mapping = pd.DataFrame(
        {
            "Source column": [item.source_column for item in st.session_state["assignments"]],
            "Canonical field": [item.accepted_field or "Unmapped" for item in st.session_state["assignments"]],
            "Match status": [_assignment_status(item) for item in st.session_state["assignments"]],
        }
    )
    with st.container(border=True):
        st.markdown("**Column mapping**")
        st.dataframe(mapping, width="stretch", hide_index=True)
    with st.container(border=True):
        st.markdown("**Canonical preview**")
        if quality is None or quality.canonical_frame is None:
            st.info("Validate a complete mapping to see the canonical columns, parsed dates, and numbers.")
            return
        canonical = quality.canonical_frame
        st.caption(
            f"Showing {min(len(canonical), _ROW_DISPLAY_LIMIT)} of {len(canonical):,} transformed rows. "
            f"Missing values stay missing. {preview.row_count:,} source rows are still in the upload."
        )
        st.dataframe(canonical.head(_ROW_DISPLAY_LIMIT), width="stretch")


def _render_mapping() -> None:
    if st.session_state.get("mapping_notice"):
        st.warning(st.session_state["mapping_notice"])
    st.caption(
        "Suggested fields come from the retail schema. Ambiguous columns stay unused until you confirm them. "
        "Optional fields and unrelated columns can stay unmapped."
    )
    token = _widget_token()
    options = [UNMAPPED_LABEL, *canonical_field_names()]
    for item in st.session_state["assignments"]:
        with st.container(border=True):
            source, control, confirm = st.columns([1.15, 1.3, 0.9])
            source.markdown(f"**{item.source_column}**")
            source.caption(_assignment_status(item))
            role = _role_label(item.canonical_field or item.suggested_field)
            if item.ambiguous_message:
                source.caption(item.ambiguous_message)
            elif item.suggested_field and item.canonical_field is None:
                source.caption(f"Suggested field: {item.suggested_field}")
            field_key = _field_key(token, item.source_column)
            if field_key not in st.session_state:
                st.session_state[field_key] = _label(item.canonical_field)
            control.selectbox(
                f"Canonical field for {item.source_column}",
                options,
                key=field_key,
                on_change=_mapping_changed,
                args=(item.source_column,),
            )
            if role:
                control.caption(role)
            if item.canonical_field and item.canonical_field in _FIELD_DETAILS:
                control.caption(_FIELD_DETAILS[item.canonical_field].description)
            if item.is_ambiguous and item.canonical_field:
                confirm_key = _confirm_key(token, item.source_column)
                if confirm_key not in st.session_state:
                    st.session_state[confirm_key] = item.confirmed
                confirm.checkbox(
                    "Confirm mapping",
                    key=confirm_key,
                    on_change=_mapping_changed,
                    args=(item.source_column,),
                )


def _render_validation() -> None:
    with st.container(border=True):
        st.markdown("**Run validation**")
        labels = [option.label for option in DATE_FORMAT_OPTIONS]
        if st.session_state.get("date_format_choice") not in labels:
            st.session_state["date_format_choice"] = labels[0]
        # The selectbox key is removed when this page is not on screen. Keep the
        # analyst's choice in a separate value so the active dataset stays put.
        if "date_format_widget" not in st.session_state:
            st.session_state["date_format_widget"] = st.session_state["date_format_choice"]
        st.selectbox(
            "Date format",
            labels,
            key="date_format_widget",
            help=(
                "Automatic accepts ISO dates and calendar dates that have only one valid reading. "
                "MM/DD/YYYY and DD/MM/YYYY are applied only when selected."
            ),
            on_change=_refresh_validation_for_date_format,
        )
        st.write(
            "Choose the date format used in the file. Ambiguous dates such as 02/03/2016 are not guessed. "
            "Every uploaded row stays in the result."
        )
        _render_date_examples()
        if st.button("Validate dataset", type="primary"):
            _run_validation()
    quality = st.session_state.get("quality_result")
    if quality is None:
        st.info("Validate the dataset to see blocking errors, warnings, and notices.")
        return
    loaded = st.session_state.get("loaded")
    if loaded is not None:
        dates = interpreted_date_preview(
            loaded.frame,
            accepted_mapping(tuple(st.session_state["assignments"])),
            quality.canonical_frame,
        )
        if not dates.empty:
            st.markdown("**Interpreted dates**")
            st.caption("Original date text is unchanged. A blank interpreted date was not guessed.")
            st.dataframe(dates, width="stretch", hide_index=True)
    _render_quality(quality)


def _render_confirm() -> None:
    quality = st.session_state.get("quality_result")
    if quality is None:
        st.info("Validate the dataset before confirming it.")
        return
    with st.container(border=True):
        st.markdown("**Publication**")
        st.write(
            "Publishing makes this the active dataset for the seven sections in this browser session. "
            "The Sample Superstore file is not changed, and the upload is not saved to disk."
        )
        if quality.status == STATUS_BLOCKED or quality.canonical_frame is None:
            st.error("Fix the blocking errors before publication. No rows were deleted.")
        elif quality.status == STATUS_REVIEW:
            st.warning("Warnings need an explicit acceptance before this upload can be prepared.")
            st.checkbox("I have reviewed the warnings and accept them", key="accept_upload_warnings")
            if st.button("Publish for the next phase", type="primary"):
                _publish(require_acceptance=True)
        else:
            st.success("Only informational notices remain. This upload can be prepared.")
            if st.button("Publish for the next phase", type="primary"):
                _publish(require_acceptance=False)
        if st.button("Restore Sample Superstore", key="restore_sample_from_upload"):
            st.session_state["step_notice"] = restore_sample_dataset()
            st.rerun()
    pending = get_pending_publication()
    active = get_active_dataset()
    if pending is not None and active is not None and active.kind == DATASET_KIND_RETAILER:
        st.success(
            f"Active dataset: Retailer upload — {pending.source_name}. "
            f"{pending.row_count:,} rows are now used by the seven sections in this session. "
            "The Sample Superstore file was not changed."
        )
    elif active is not None and active.kind != DATASET_KIND_RETAILER:
        st.caption("The active dataset is Sample Superstore.")


def _render_navigation() -> None:
    step = int(st.session_state["upload_step"])
    _spacer, back, forward = st.columns([4, 1, 1])
    if step > 1 and back.button("Back", width="stretch"):
        st.session_state["upload_step"] = step - 1
        st.session_state["step_notice"] = None
        st.rerun()
    if step < len(STEPS) and forward.button("Continue", type="primary", width="stretch"):
        loaded = st.session_state.get("loaded")
        if step == 1 and loaded is None:
            st.session_state["step_notice"] = "Upload a CSV or Excel file to continue."
        elif step == VALIDATE_STEP and st.session_state.get("quality_result") is None:
            st.session_state["step_notice"] = "Validate the dataset before previewing it."
        else:
            st.session_state["upload_step"] = step + 1
            st.session_state["step_notice"] = None
        st.rerun()


def _render_quality(quality) -> None:
    first, second, third, fourth = st.columns(4)
    first.metric("Uploaded rows", f"{quality.input_row_count:,}")
    second.metric("Rows without warnings or errors", f"{quality.valid_row_count:,}")
    third.metric("Rows with warnings", f"{quality.warning_row_count:,}")
    fourth.metric("Rows with errors", f"{quality.error_row_count:,}")
    st.caption(
        "Warning rows remain in the canonical dataset. "
        "Error rows also remain in the uploaded data but block publication. "
        "No rows are silently removed."
    )
    if quality.issue_counts:
        counts = pd.DataFrame(quality.issue_counts, columns=["Rule", "Issues"])
        st.dataframe(counts, width="stretch", hide_index=True)
    exported = export_validation_report(quality)
    download_issues, download_summary = st.columns(2)
    download_issues.download_button(
        "Download validation issues",
        data=exported.issues_csv,
        file_name="validation-issues.csv",
        mime="text/csv",
    )
    download_summary.download_button(
        "Download validation summary",
        data=exported.summary_csv,
        file_name="validation-summary.csv",
        mime="text/csv",
    )
    _render_issue_group(quality, Severity.ERROR, "Blocking errors", "No blocking errors.")
    _render_issue_group(quality, Severity.WARNING, "Warnings", "No warnings.")
    _render_issue_group(quality, Severity.INFO, "Informational notices", "No informational notices.")


def _render_issue_group(quality, severity: str, title: str, empty: str) -> None:
    issues = [issue for issue in quality.issues if issue.severity == severity]
    with st.container(border=True):
        st.markdown(f"**{title}**")
        if not issues:
            st.info(empty)
            return
        st.caption(f"{len(issues)} finding(s). Rows were not removed.")
        for issue in issues[:_ROW_DISPLAY_LIMIT]:
            location = "Dataset" if issue.row_position is None else f"Row {issue.row_position + 1}"
            text = f"{location} · {issue.rule_id}: {issue.explanation} {issue.action}"
            if severity == Severity.ERROR:
                st.error(text)
            elif severity == Severity.WARNING:
                st.warning(text)
            else:
                st.info(text)


def _render_date_examples() -> None:
    loaded = st.session_state.get("loaded")
    if loaded is None:
        return
    mapping = accepted_mapping(tuple(st.session_state.get("assignments") or ()))
    date_sources = [
        source
        for source, field in mapping.items()
        if _FIELD_DETAILS[field].data_type.value == "date"
    ]
    if not date_sources:
        st.caption("Map a date column to see examples from the file.")
        return
    rows = []
    for source in date_sources:
        values = [str(value) for value in loaded.frame[source].head(5).tolist()]
        rows.append({"Source column": source, "Examples from the file": ", ".join(values)})
    st.markdown("**Date examples from the file**")
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)


def _publish(*, require_acceptance: bool) -> None:
    quality = st.session_state.get("quality_result")
    loaded = st.session_state.get("loaded")
    if quality is None or loaded is None or quality.canonical_frame is None:
        st.session_state["step_notice"] = "Validate the dataset before publishing it."
        return
    if require_acceptance and not st.session_state.get("accept_upload_warnings"):
        st.session_state["step_notice"] = "Tick the warning acceptance box before publishing."
        st.rerun()
        return
    accepted = quality.with_warning_acceptance(require_acceptance)
    if not accepted.publishable:
        st.session_state["step_notice"] = "Blocking errors still prevent publication."
        st.rerun()
        return
    stage_pending_publication(
        source_name=str(st.session_state.get("file_name") or loaded.source_name),
        frame=accepted.canonical_frame,
        warnings_accepted=accepted.warnings_accepted,
        status=accepted.status,
    )
    try:
        activate_pending_publication()
    except DatasetActivationError as exc:
        st.session_state["step_notice"] = exc.message
        st.rerun()
        return
    st.session_state["quality_result"] = accepted
    st.session_state["validation_report"] = session_report_for(
        loaded.frame,
        tuple(st.session_state["assignments"]),
        date_format=_selected_date_format(),
        accept_warnings=require_acceptance,
    )
    st.session_state["step_notice"] = None


def _role_label(field_name: str | None) -> str:
    spec = _FIELD_DETAILS.get(field_name or "")
    if spec is None:
        return ""
    if spec.role is FieldRole.REQUIRED:
        return "Required for publication"
    if spec.role is FieldRole.CONDITIONAL:
        return "Optional for publication. Needed for some measures."
    return "Optional"


def _format_size(size: int) -> str:
    if size < 1024:
        return f"{size} B"
    if size < 1024 * 1024:
        return f"{size / 1024:.1f} KB"
    return f"{size / (1024 * 1024):.1f} MB"


def _show_rows(frame: pd.DataFrame, empty_message: str) -> None:
    if frame.empty:
        st.info(empty_message)
        return
    visible = min(len(frame), _ROW_DISPLAY_LIMIT)
    st.caption(f"Showing {visible} of {len(frame)} rows. No uploaded rows were removed.")
    st.dataframe(frame.head(_ROW_DISPLAY_LIMIT), width="stretch")


def _sync_file(uploaded: object) -> None:
    token = str(getattr(uploaded, "file_id", "")) or f"{getattr(uploaded, 'name', '')}:{getattr(uploaded, 'size', 0)}"
    if st.session_state.get("file_token") == token:
        if not st.session_state.get("file_hash") and st.session_state.get("file_bytes"):
            st.session_state["file_hash"] = hashlib.sha256(st.session_state["file_bytes"]).hexdigest()
        return
    data = uploaded.getvalue()
    name = Path(str(getattr(uploaded, "name", "upload"))).name
    _clear_mapping_widgets()
    st.session_state["file_token"] = token
    st.session_state["file_hash"] = hashlib.sha256(data).hexdigest()
    st.session_state["file_name"] = name
    st.session_state["file_bytes"] = data
    st.session_state["sheet_names"] = _sheet_names(name, data)
    if st.session_state["sheet_names"]:
        st.session_state["selected_sheet"] = st.session_state["sheet_names"][0]
    st.session_state["loaded"] = None
    st.session_state["loaded_token"] = None
    st.session_state["assignments"] = ()
    st.session_state["validation_report"] = None
    st.session_state["quality_result"] = None
    st.session_state["mapping_notice"] = None
    st.session_state["upload_step"] = 1
    cancel_pending_publication()


def _ensure_loaded() -> None:
    data = st.session_state.get("file_bytes")
    name = st.session_state.get("file_name")
    if not data or not name:
        return
    sheet = st.session_state.get("selected_sheet") if _is_excel(name) and st.session_state.get("sheet_names") else None
    token = (st.session_state.get("file_token"), sheet)
    if st.session_state.get("loaded_token") == token and st.session_state.get("loaded") is not None:
        return
    buffer = BytesIO(data)
    buffer.name = name
    try:
        loaded = load_table(buffer, sheet=sheet)
    except FileLoadError as exc:
        st.session_state["load_error"] = str(exc)
        st.session_state["loaded"] = None
        st.session_state["assignments"] = ()
        st.session_state["loaded_token"] = token
        st.session_state["validation_report"] = None
        st.session_state["quality_result"] = None
        return
    prepared = prepare_upload(loaded)
    _clear_mapping_widgets()
    st.session_state["load_error"] = None
    st.session_state["loaded"] = loaded
    st.session_state["assignments"] = prepared.assignments
    st.session_state["loaded_token"] = token
    st.session_state["validation_report"] = None
    st.session_state["quality_result"] = None
    st.session_state["step_notice"] = None


def _sheet_names(name: str, data: bytes) -> tuple[str, ...]:
    if not _is_excel(name):
        st.session_state["load_error"] = None
        return ()
    buffer = BytesIO(data)
    buffer.name = name
    try:
        names = list_worksheets(buffer)
    except FileLoadError as exc:
        st.session_state["load_error"] = str(exc)
        return ()
    st.session_state["load_error"] = None
    return names


def _clear_file_state() -> None:
    _clear_mapping_widgets()
    for key in (
        "file_token",
        "file_hash",
        "file_bytes",
        "file_name",
        "loaded",
        "loaded_token",
        "validation_report",
        "quality_result",
        "load_error",
        "mapping_notice",
    ):
        st.session_state[key] = None
    st.session_state["sheet_names"] = ()
    st.session_state["assignments"] = ()
    st.session_state["upload_step"] = 1
    cancel_pending_publication()


def _clear_mapping_widgets() -> None:
    for key in list(st.session_state.keys()):
        if str(key).startswith(("map::", "confirm::")):
            del st.session_state[key]


def _selected_date_format() -> str | None:
    label = str(st.session_state.get("date_format_choice") or DATE_FORMAT_OPTIONS[0].label)
    return strptime_for_date_label(label)


def _run_validation() -> None:
    loaded = st.session_state.get("loaded")
    if loaded is None:
        return
    report = session_report_for(
        loaded.frame,
        tuple(st.session_state["assignments"]),
        date_format=_selected_date_format(),
    )
    st.session_state["validation_report"] = report
    st.session_state["quality_result"] = report.quality


def _refresh_validation_for_date_format() -> None:
    """Run validation again when the analyst changes the date format."""
    chosen = st.session_state.get("date_format_widget")
    if chosen is not None:
        st.session_state["date_format_choice"] = chosen
    if st.session_state.get("loaded") is not None:
        _run_validation()


def _mapping_changed(source_column: str) -> None:
    token = _widget_token()
    field_key = _field_key(token, source_column)
    confirm_key = _confirm_key(token, source_column)
    label = st.session_state.get(field_key, UNMAPPED_LABEL)
    canonical = None if label in {None, UNMAPPED_LABEL} else str(label)
    assignments = tuple(st.session_state["assignments"])
    previous = next(item for item in assignments if item.source_column == source_column)
    if canonical != previous.canonical_field:
        st.session_state[confirm_key] = False
    confirmed = bool(st.session_state.get(confirm_key, False))
    result = apply_assignment(assignments, source_column, canonical, confirmed=confirmed)
    if result.message:
        st.session_state[field_key] = _label(previous.canonical_field)
        st.session_state[confirm_key] = previous.confirmed
        st.session_state["mapping_notice"] = result.message
        return
    st.session_state["assignments"] = result.assignments
    st.session_state["validation_report"] = None
    st.session_state["quality_result"] = None
    st.session_state["mapping_notice"] = None
    cancel_pending_publication()


def _assignment_status(item: ColumnAssignment) -> str:
    if item.accepted_field:
        return f"Mapped to {item.accepted_field}"
    if item.is_ambiguous and item.canonical_field:
        return "Needs confirmation"
    if item.is_ambiguous:
        return "Ambiguous suggestion"
    return "Unmapped"


def _label(field_name: str | None) -> str:
    return UNMAPPED_LABEL if field_name is None else field_name


def _widget_token() -> str:
    file_token, sheet = st.session_state.get("loaded_token") or ("", None)
    return f"{file_token}:{sheet or ''}"


def _field_key(token: str, source_column: str) -> str:
    return f"map::{token}::{source_column}"


def _confirm_key(token: str, source_column: str) -> str:
    return f"confirm::{token}::{source_column}"


def _is_excel(name: str) -> bool:
    return Path(name).suffix.casefold() in {".xlsx", ".xls"}
