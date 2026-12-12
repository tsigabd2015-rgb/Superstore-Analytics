"""Prepare an in-memory upload for the canonical retail schema.

This module decides which suggested mappings are accepted, applies manual
corrections, and turns ``validate_upload`` into a summary the interface can
show. It does not read files, write customer data, or drop rows.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from typing import Mapping

import pandas as pd

from src.data.file_loader import LoadedTable
from src.data.quality import RetailValidation, validate_retail_quality
from src.data.schema import (
    EXPLICIT_DATE_FORMATS,
    FieldType,
    ValidationMessage,
    field_metadata,
    mapping_feedback,
    suggest_column_mapping,
    validate_upload,
)

SAMPLE_ROWS = 20
UNMAPPED_LABEL = "Leave unmapped"
_NUMBER_PATTERN = re.compile(r"-?(?:0|[1-9]\d*)(?:\.\d+)?")
_ISO_DATE_PATTERN = re.compile(r"\d{4}-\d{2}-\d{2}")
_FIELD_SPECS = {field.name: field for field in field_metadata()}
_MAPPING_ERROR_CODES = frozenset(
    {
        "missing_required_field",
        "duplicate_mapping",
        "unknown_field",
        "missing_source_column",
    }
)


@dataclass(frozen=True)
class ColumnProfile:
    """Display facts for one original uploaded column."""

    name: str
    stored_type: str
    detected_type: str
    missing_count: int


@dataclass(frozen=True)
class TablePreview:
    """A read-only view of an upload. The source frame is unchanged."""

    source_name: str
    file_format: str
    sheet_name: str | None
    row_count: int
    column_count: int
    columns: tuple[ColumnProfile, ...]
    sample: pd.DataFrame


@dataclass(frozen=True)
class ColumnAssignment:
    """One source column and the canonical field the user has selected."""

    source_column: str
    canonical_field: str | None
    suggested_field: str | None
    ambiguous_fields: tuple[str, ...]
    ambiguous_message: str | None
    confirmed: bool

    @property
    def is_ambiguous(self) -> bool:
        """Return whether the suggestion needs an explicit confirmation."""
        return bool(self.ambiguous_fields)

    @property
    def accepted_field(self) -> str | None:
        """Return the field that may be sent to schema validation."""
        if self.canonical_field is None:
            return None
        if self.is_ambiguous and not self.confirmed:
            return None
        return self.canonical_field


@dataclass(frozen=True)
class PreparedUpload:
    """Preview plus the mapping editor state for a newly loaded table."""

    preview: TablePreview
    assignments: tuple[ColumnAssignment, ...]


@dataclass(frozen=True)
class AssignmentUpdate:
    """Result of a manual mapping change."""

    assignments: tuple[ColumnAssignment, ...]
    message: str | None


@dataclass(frozen=True)
class DateFormatOption:
    """One date-format choice that can be passed to schema validation."""

    label: str
    strptime: str | None


DATE_FORMAT_OPTIONS: tuple[DateFormatOption, ...] = (
    DateFormatOption("Automatic (unambiguous dates only)", None),
    *(DateFormatOption(label, pattern) for label, pattern in EXPLICIT_DATE_FORMATS),
)
DATE_PREVIEW_ROWS = 8
_DATE_PREVIEW_COLUMNS = (
    "Field",
    "Source column",
    "Original value",
    "Interpreted date",
    "Result",
)


@dataclass(frozen=True)
class UploadSessionReport:
    """Quality result stored for the upload screen.

    ``ready`` means this session may publish the canonical table as its active
    dataset. Warnings are ready only after explicit acceptance. Publication
    replaces that session dataset. It does not replace the Sample Superstore
    files.
    """

    ready: bool
    canonical_frame: pd.DataFrame | None
    quality: RetailValidation


@dataclass(frozen=True)
class ValidationReport:
    """Schema validation plus row counts. Invalid rows stay in the upload."""

    ready: bool
    messages: tuple[ValidationMessage, ...]
    canonical_frame: pd.DataFrame | None
    row_count: int
    valid_count: int
    error_count: int
    valid_rows: pd.DataFrame
    error_rows: pd.DataFrame
    mandatory_gaps: tuple[str, ...]
    guidance: str
    date_preview: pd.DataFrame
    date_warning: str | None


def prepare_upload(loaded: LoadedTable, *, sample_rows: int = SAMPLE_ROWS) -> PreparedUpload:
    """Build a preview and the initial mapping suggestions for a loaded table.

    Args:
        loaded: Table returned by the file loader.
        sample_rows: Maximum number of original rows to include in the preview.

    Returns:
        Preview metadata and one assignment per source column.
    """
    return PreparedUpload(
        preview=build_preview(loaded, sample_rows=sample_rows),
        assignments=initial_assignments(list(loaded.frame.columns)),
    )


def build_preview(loaded: LoadedTable, *, sample_rows: int = SAMPLE_ROWS) -> TablePreview:
    """Describe a loaded table without changing its rows or column names.

    Args:
        loaded: Table returned by the file loader.
        sample_rows: Maximum number of leading rows to copy for display.

    Returns:
        File facts, per-column profiles, and a copy of the preview rows.
    """
    frame = loaded.frame
    profiles = tuple(_profile_column(frame[column]) for column in frame.columns)
    return TablePreview(
        source_name=loaded.source_name,
        file_format=loaded.file_format,
        sheet_name=loaded.sheet_name,
        row_count=len(frame),
        column_count=len(frame.columns),
        columns=profiles,
        sample=frame.head(sample_rows).copy(),
    )


def initial_assignments(columns: list[str] | tuple[str, ...]) -> tuple[ColumnAssignment, ...]:
    """Suggest mappings and leave ambiguous columns unselected.

    Args:
        columns: Original uploaded column names.

    Returns:
        Assignments in the uploaded column order.
    """
    suggestion = suggest_column_mapping(list(columns))
    accepted = {item.source_column: item.canonical_field for item in suggestion.accepted}
    ambiguous = {
        source: item
        for item in suggestion.ambiguous
        for source in item.source_columns
    }
    assignments: list[ColumnAssignment] = []
    for column in columns:
        if column in accepted:
            field = accepted[column]
            assignments.append(ColumnAssignment(column, field, field, (), None, True))
            continue
        match = ambiguous.get(column)
        if match is None:
            assignments.append(ColumnAssignment(column, None, None, (), None, False))
            continue
        suggested = match.canonical_fields[0] if len(match.canonical_fields) == 1 else None
        assignments.append(
            ColumnAssignment(
                column,
                None,
                suggested,
                match.canonical_fields,
                match.message,
                False,
            )
        )
    return tuple(assignments)


def apply_assignment(
    assignments: tuple[ColumnAssignment, ...],
    source_column: str,
    canonical_field: str | None,
    *,
    confirmed: bool,
) -> AssignmentUpdate:
    """Change one mapping without giving two columns the same canonical field.

    Ambiguous columns stay out of the accepted mapping until ``confirmed`` is
    true. Unambiguous columns are accepted as soon as a field is selected.

    Args:
        assignments: Current editor state.
        source_column: Uploaded column to change.
        canonical_field: Canonical field, or ``None`` to leave the column unused.
        confirmed: Whether the user confirmed an ambiguous suggestion.

    Returns:
        The next editor state. When the change is rejected, the state is unchanged
        and ``message`` explains why.
    """
    current = {item.source_column: item for item in assignments}
    item = current.get(source_column)
    if item is None:
        return AssignmentUpdate(
            assignments,
            f"Column '{source_column}' is not in the uploaded file.",
        )
    if canonical_field is not None and canonical_field not in _FIELD_SPECS:
        return AssignmentUpdate(assignments, f"'{canonical_field}' is not a canonical field.")
    if canonical_field is not None:
        holder = next(
            (
                other.source_column
                for other in assignments
                if other.source_column != source_column and other.canonical_field == canonical_field
            ),
            None,
        )
        if holder is not None:
            return AssignmentUpdate(
                assignments,
                (
                    f"{canonical_field} is already mapped from '{holder}'. "
                    "Choose one source column for that field."
                ),
            )
    if canonical_field is None:
        confirmed_value = False
    elif item.is_ambiguous:
        confirmed_value = confirmed
    else:
        confirmed_value = True
    updated = replace(item, canonical_field=canonical_field, confirmed=confirmed_value)
    return AssignmentUpdate(
        tuple(updated if current.source_column == source_column else current for current in assignments),
        None,
    )


def accepted_mapping(assignments: tuple[ColumnAssignment, ...]) -> dict[str, str]:
    """Return confirmed source-to-canonical pairs.

    Args:
        assignments: Current editor state.

    Returns:
        Mapping safe to pass to the schema validators.
    """
    return {
        item.source_column: field
        for item in assignments
        if (field := item.accepted_field) is not None
    }


def review_upload(
    frame: pd.DataFrame,
    assignments: tuple[ColumnAssignment, ...],
    *,
    date_format: str | None = None,
) -> ValidationReport:
    """Validate a mapping and classify rows without removing any of them.

    Args:
        frame: Original uploaded table.
        assignments: Current editor state.
        date_format: Optional explicit date format forwarded to schema validation.

    Returns:
        Readiness, schema messages, and copies of the valid and invalid rows.
    """
    pending = _pending_messages(assignments)
    mapping = accepted_mapping(assignments)
    try:
        validated = validate_upload(frame, mapping, date_format=date_format or None)
    except (TypeError, ValueError):
        pending = (
            ValidationMessage(
                "error",
                "invalid_date_format",
                "order_date",
                "The date format could not be applied. Use a Python date format such as %m/%d/%Y.",
            ),
            *pending,
        )
        return _report(frame, None, pending, mapping, date_format)
    messages = pending + validated.messages
    feedback = mapping_feedback(list(frame.columns), mapping)
    warnings = tuple(message for message in feedback if message.level == "warning")
    notices = tuple(message for message in feedback if message.level == "info")
    messages = (*messages, *warnings)
    mapping_blocked = pending or any(message.code in _MAPPING_ERROR_CODES for message in validated.messages)
    if not mapping_blocked:
        messages = (*messages, *notices)
    return _report(frame, validated.canonical_frame, messages, mapping, date_format)


def session_report_for(
    frame: pd.DataFrame,
    assignments: tuple[ColumnAssignment, ...],
    *,
    date_format: str | None = None,
    accept_warnings: bool = False,
) -> UploadSessionReport:
    """Run the retail quality engine for the current mapping.

    The input frame is not modified. Warning acceptance is recorded on the
    quality result and does not delete issues.
    """
    quality = validate_retail_quality(frame, accepted_mapping(assignments), date_format=date_format)
    if accept_warnings:
        quality = quality.with_warning_acceptance(True)
    return UploadSessionReport(
        ready=quality.publishable,
        canonical_frame=None if quality.canonical_frame is None else quality.canonical_frame.copy(),
        quality=quality,
    )


def interpreted_date_preview(
    frame: pd.DataFrame,
    mapping: Mapping[str, str],
    canonical: pd.DataFrame | None,
    *,
    limit: int = DATE_PREVIEW_ROWS,
) -> pd.DataFrame:
    """Show original date text beside the parsed canonical date.

    Args:
        frame: Uploaded table. It is not modified.
        mapping: Accepted source column to canonical field.
        canonical: Canonical copy from quality validation.
        limit: Maximum source rows to include.

    Returns:
        A display table. Missing and unparsed dates stay blank in the
        interpreted column.
    """
    columns = list(_DATE_PREVIEW_COLUMNS)
    if canonical is None:
        return pd.DataFrame(columns=columns)
    date_pairs = [
        (source, field_name)
        for source, field_name in mapping.items()
        if _FIELD_SPECS[field_name].data_type is FieldType.DATE
    ]
    rows: list[dict[str, str]] = []
    shown = 0
    for index in frame.index:
        if shown >= limit or not date_pairs:
            break
        for source, field_name in date_pairs:
            original = frame.at[index, source]
            text = _blank_text(original)
            if text is None:
                interpreted, result = "", "Missing"
            else:
                parsed = canonical.at[index, field_name]
                if pd.isna(parsed):
                    interpreted, result = "", "Not interpreted"
                else:
                    interpreted, result = str(pd.Timestamp(parsed).date()), "Interpreted"
            rows.append(
                {
                    "Field": field_name,
                    "Source column": source,
                    "Original value": "" if text is None else text,
                    "Interpreted date": interpreted,
                    "Result": result,
                }
            )
        shown += 1
    return pd.DataFrame(rows, columns=columns)


def canonical_field_names() -> tuple[str, ...]:
    """Return canonical field names in schema order."""
    return tuple(field.name for field in field_metadata())


def strptime_for_date_label(label: str) -> str | None:
    """Return the schema date format for a date-format label.

    Args:
        label: Label from ``DATE_FORMAT_OPTIONS``.

    Returns:
        A ``strptime`` pattern, or ``None`` when only unambiguous dates are accepted.
    """
    for option in DATE_FORMAT_OPTIONS:
        if option.label == label:
            return option.strptime
    return None


def _report(
    frame: pd.DataFrame,
    canonical: pd.DataFrame | None,
    messages: tuple[ValidationMessage, ...],
    mapping: dict[str, str],
    date_format: str | None,
) -> ValidationReport:
    gaps = tuple(
        message.field
        for message in messages
        if message.code == "missing_required_field" and message.field
    )
    errors = [message for message in messages if message.level == "error"]
    if canonical is None:
        valid_rows = frame.iloc[0:0].copy()
        error_rows = frame.iloc[0:0].copy()
        valid_count = 0
        error_count = 0
    else:
        error_mask = _error_mask(frame, canonical, mapping)
        valid_rows = frame.loc[~error_mask].copy()
        error_rows = frame.loc[error_mask].copy()
        valid_count = int((~error_mask).sum())
        error_count = int(error_mask.sum())
    ready = not errors
    return ValidationReport(
        ready=ready,
        messages=messages,
        canonical_frame=None if errors else canonical,
        row_count=len(frame),
        valid_count=valid_count,
        error_count=error_count,
        valid_rows=valid_rows,
        error_rows=error_rows,
        mandatory_gaps=gaps,
        guidance=_guidance(ready, gaps, error_count, len(frame), messages),
        date_preview=_date_preview(frame, canonical, mapping, date_format),
        date_warning=_ambiguous_date_warning(messages),
    )


def _pending_messages(assignments: tuple[ColumnAssignment, ...]) -> tuple[ValidationMessage, ...]:
    messages: list[ValidationMessage] = []
    for item in assignments:
        if item.canonical_field is None or not item.is_ambiguous or item.confirmed:
            continue
        options = ", ".join(item.ambiguous_fields)
        messages.append(
            ValidationMessage(
                "error",
                "ambiguous_unconfirmed",
                item.canonical_field,
                (
                    f"'{item.source_column}' matches {options}. "
                    "Confirm that mapping before it is accepted."
                ),
            )
        )
    return tuple(messages)


def _ambiguous_date_warning(messages: tuple[ValidationMessage, ...]) -> str | None:
    if not any("ambiguous calendar date" in message.message for message in messages):
        return None
    return (
        "Some dates can be read as either MM/DD/YYYY or DD/MM/YYYY. "
        "Choose one of those formats. Ambiguous dates were not guessed."
    )


def _date_preview(
    frame: pd.DataFrame,
    canonical: pd.DataFrame | None,
    mapping: dict[str, str],
    date_format: str | None,
) -> pd.DataFrame:
    if canonical is None:
        return pd.DataFrame(columns=list(_DATE_PREVIEW_COLUMNS))
    date_pairs = [
        (source, field_name)
        for source, field_name in mapping.items()
        if _FIELD_SPECS[field_name].data_type is FieldType.DATE
    ]
    rows: list[dict[str, str]] = []
    shown = 0
    for index in frame.index:
        if shown >= DATE_PREVIEW_ROWS or not date_pairs:
            break
        contributed = False
        for source, field_name in date_pairs:
            original = frame.at[index, source]
            text = _blank_text(original)
            if text is None:
                interpreted, result = "", "Missing"
            else:
                parsed = canonical.at[index, field_name]
                if pd.isna(parsed):
                    interpreted, result = _classify_unparsed_date(text, date_format)
                else:
                    interpreted, result = str(pd.Timestamp(parsed).date()), "Interpreted"
            rows.append(
                {
                    "Field": field_name,
                    "Source column": source,
                    "Original value": "" if text is None else text,
                    "Interpreted date": interpreted,
                    "Result": result,
                }
            )
            contributed = True
        if contributed:
            shown += 1
    return pd.DataFrame(rows, columns=list(_DATE_PREVIEW_COLUMNS))


def _classify_unparsed_date(value: str, date_format: str | None) -> tuple[str, str]:
    sample = pd.DataFrame({"order_date": [value], "sales": ["1"]})
    outcome = validate_upload(
        sample,
        {"order_date": "order_date", "sales": "sales"},
        date_format=date_format,
    )
    detail = " ".join(message.message for message in outcome.messages)
    if "ambiguous calendar date" in detail:
        return "", "Ambiguous"
    return "", "Not interpreted"


def _guidance(
    ready: bool,
    gaps: tuple[str, ...],
    error_count: int,
    row_count: int,
    messages: tuple[ValidationMessage, ...],
) -> str:
    if ready:
        return (
            f"Ready for analytics. All {row_count} uploaded rows remain in this session. "
            "The file was not written to disk. Analytics pages use this validated table "
            "until the dataset changes or the session ends."
        )
    if gaps:
        names = ", ".join(gaps)
        return (
            f"Map {names} to make this dataset ready for analytics. "
            "Those fields are mandatory for sales analysis."
        )
    if any(message.code == "ambiguous_unconfirmed" for message in messages):
        return (
            "Confirm each ambiguous mapping, or leave that column unmapped, "
            "to make this dataset ready for analytics."
        )
    if any(message.code == "duplicate_mapping" for message in messages):
        return (
            "Choose one source column for each canonical field to make this dataset "
            "ready for analytics."
        )
    if error_count:
        return (
            f"{error_count} of {row_count} rows contain invalid values. "
            "Every uploaded row was kept. Correct the file or the mapping, then validate again."
        )
    return "Review the validation messages, then validate again."


def _profile_column(values: pd.Series) -> ColumnProfile:
    detected = _detect_type(values)
    missing = sum(1 for value in values.tolist() if _blank_text(value) is None)
    return ColumnProfile(str(values.name), str(values.dtype), detected, missing)


def _detect_type(values: pd.Series) -> str:
    kinds: set[str] = set()
    for value in values.tolist():
        text = _blank_text(value)
        if text is not None:
            kinds.add(_value_kind(text))
    if not kinds:
        return "empty"
    if len(kinds) == 1:
        return next(iter(kinds))
    return "mixed"


def _value_kind(text: str) -> str:
    if _ISO_DATE_PATTERN.fullmatch(text):
        return "date"
    if _NUMBER_PATTERN.fullmatch(text):
        return "number"
    return "text"


def _error_mask(
    frame: pd.DataFrame,
    canonical: pd.DataFrame,
    mapping: dict[str, str],
) -> pd.Series:
    mask = pd.Series(False, index=frame.index)
    for source, field_name in mapping.items():
        spec = _FIELD_SPECS[field_name]
        missing_parsed = canonical[field_name].isna()
        if spec.required:
            mask = mask | missing_parsed
            continue
        if spec.data_type is FieldType.STRING:
            continue
        source_blank = frame[source].map(lambda value: _blank_text(value) is None)
        mask = mask | (missing_parsed & ~source_blank)
    return mask


def _blank_text(value: object) -> str | None:
    if value is None or value is pd.NA:
        return None
    try:
        if pd.isna(value):
            return None
    except TypeError:
        return str(value).strip() or None
    text = str(value).strip()
    return text or None
