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

from src.data.file_loader import FileLoadError, list_worksheets, load_table
from src.data.schema import field_metadata
from src.data.upload_workflow import (
    DATE_FORMAT_OPTIONS,
    UNMAPPED_LABEL,
    ColumnAssignment,
    apply_assignment,
    canonical_field_names,
    prepare_upload,
    review_upload,
    strptime_for_date_label,
)

STEPS = (
    "Upload file",
    "Preview data",
    "Column mapping",
    "Data validation",
    "Validation summary",
)
_FIELD_DETAILS = {field.name: field.description for field in field_metadata()}
_ROW_DISPLAY_LIMIT = 100


def render_upload_page() -> None:
    """Render the five-step upload, mapping, and validation workflow."""
    _init_state()
    from dashboard.layout import render_heading

    render_heading(
        "Data",
        "Data Upload",
        "Load a transaction export, review it, map columns, and validate the dataset for analytics.",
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
        _render_preview()
    elif step == 3:
        _render_mapping()
    elif step == 4:
        _render_validation()
    else:
        _render_summary()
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
        st.write("CSV and Excel xlsx files. Drag a file into the area or browse for one.")
        uploaded = st.file_uploader(
            "Retail export",
            type=["csv", "xlsx"],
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
            metric_columns = st.columns(5)
            metric_columns[0].metric("File", preview.source_name)
            metric_columns[1].metric("Format", preview.file_format.upper())
            metric_columns[2].metric("Rows", f"{preview.row_count:,}")
            metric_columns[3].metric("Columns", preview.column_count)
            metric_columns[4].metric("Worksheet", preview.sheet_name or "—")


def _render_upload_guidance() -> None:
    with st.container(border=True):
        st.markdown("**Accepted exports**")
        st.write(
            "Use a transaction or order-line file. The first row supplies the column names. "
            "After the file loads, continue to the preview. The upload is kept in this session only."
        )


def _render_preview() -> None:
    loaded = st.session_state["loaded"]
    preview = prepare_upload(loaded).preview
    with st.container(border=True):
        st.markdown("**Column profile**")
        st.write("Types are detected for review. Identifier text is left as stored, including leading zeros.")
        profile = pd.DataFrame(
            {
                "Column": [item.name for item in preview.columns],
                "Stored type": [item.stored_type for item in preview.columns],
                "Detected type": [item.detected_type for item in preview.columns],
                "Missing values": [item.missing_count for item in preview.columns],
            }
        )
        st.dataframe(profile, width="stretch", hide_index=True)
    with st.container(border=True):
        st.markdown("**First rows**")
        st.caption(
            f"Showing {len(preview.sample)} of {preview.row_count} rows with the original column names. "
            "No rows were removed."
        )
        st.dataframe(preview.sample, width="stretch")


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
            if item.canonical_field and item.canonical_field in _FIELD_DETAILS:
                control.caption(_FIELD_DETAILS[item.canonical_field])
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
            "Validation uses the current mapping. Invalid rows stay in the upload and are listed separately."
        )
        if st.button("Validate dataset", type="primary"):
            _run_validation()
    report = st.session_state.get("validation_report")
    if report is None:
        st.info("Validate the dataset to see errors, warnings, and row results.")
        return
    if report.date_warning:
        st.warning(report.date_warning)
    if not report.date_preview.empty:
        st.markdown("**Interpreted dates**")
        st.caption(
            "Sample of the original date text and the date used for validation. "
            "The uploaded file was not changed."
        )
        st.dataframe(report.date_preview, width="stretch", hide_index=True)
    _render_messages(report.messages)
    first, second, third = st.columns(3)
    first.metric("Uploaded rows", report.row_count)
    second.metric("Valid rows", report.valid_count)
    third.metric("Rows with errors", report.error_count)
    with st.container(border=True):
        st.markdown("**Valid rows**")
        _show_rows(report.valid_rows, "No valid rows are available for this mapping yet.")
    with st.container(border=True):
        st.markdown("**Rows with errors**")
        _show_rows(report.error_rows, "No rows with invalid values were found.")


def _render_summary() -> None:
    report = st.session_state.get("validation_report")
    if report is None:
        st.info("Run validation before reading the summary.")
        return
    with st.container(border=True):
        if report.ready:
            st.success("Ready for analytics")
        else:
            st.warning("Action required before analytics")
        st.write(report.guidance)
        if report.mandatory_gaps:
            st.write("Mandatory fields still needed: " + ", ".join(report.mandatory_gaps))
    _render_messages(report.messages)
    with st.container(border=True):
        st.markdown("**Next step**")
        if report.ready:
            st.write(
                "This validated table is the active dataset for the other pages in this session. "
                "It stays in memory and is not written to disk."
            )
        else:
            st.write("Return to column mapping or replace the source file, then validate again.")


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
        elif step == 4 and st.session_state.get("validation_report") is None:
            st.session_state["step_notice"] = "Validate the dataset to open the summary."
        else:
            st.session_state["upload_step"] = step + 1
            st.session_state["step_notice"] = None
        st.rerun()


def _render_messages(messages: tuple) -> None:
    for message in messages:
        if message.level == "warning":
            st.warning(message.message)
        else:
            st.error(message.message)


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
    st.session_state["mapping_notice"] = None
    st.session_state["upload_step"] = 1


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
        return
    prepared = prepare_upload(loaded)
    _clear_mapping_widgets()
    st.session_state["load_error"] = None
    st.session_state["loaded"] = loaded
    st.session_state["assignments"] = prepared.assignments
    st.session_state["loaded_token"] = token
    st.session_state["validation_report"] = None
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
        "load_error",
        "mapping_notice",
    ):
        st.session_state[key] = None
    st.session_state["sheet_names"] = ()
    st.session_state["assignments"] = ()
    st.session_state["upload_step"] = 1


def _clear_mapping_widgets() -> None:
    for key in list(st.session_state.keys()):
        if str(key).startswith(("map::", "confirm::")):
            del st.session_state[key]


def _run_validation() -> None:
    loaded = st.session_state.get("loaded")
    if loaded is None:
        return
    label = str(st.session_state.get("date_format_choice") or DATE_FORMAT_OPTIONS[0].label)
    st.session_state["validation_report"] = review_upload(
        loaded.frame,
        tuple(st.session_state["assignments"]),
        date_format=strptime_for_date_label(label),
    )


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
    st.session_state["mapping_notice"] = None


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
    return Path(name).suffix.casefold() == ".xlsx"
