"""Tests for upload preview, mapping edits, and validation summary."""

from __future__ import annotations

from io import BytesIO

import pandas as pd

from src.data.file_loader import load_table
from src.data.upload_workflow import (
    ColumnAssignment,
    accepted_mapping,
    apply_assignment,
    initial_assignments,
    prepare_upload,
    review_upload,
)


def _orders() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Order Date": ["2016-11-08", "2017-01-03"],
            "Sales": ["12.50", "4"],
            "Postal Code": ["05408", "01841"],
            "Internal Notes": ["priority", ""],
        }
    )


def test_file_upload_prepares_original_rows_and_types() -> None:
    payload = (
        "Customer ID,Postal Code,Order Date,Sales\n"
        "00010,05408,2016-11-08,12.50\n"
        "AB-2,01841,,4\n"
    ).encode("utf-8")
    source = BytesIO(payload)
    source.name = "orders.csv"
    loaded = load_table(source)
    before = loaded.frame.copy()
    prepared = prepare_upload(loaded, sample_rows=20)
    preview = prepared.preview
    assert preview.source_name == "orders.csv"
    assert preview.file_format == "csv"
    assert preview.row_count == 2
    assert preview.column_count == 4
    assert list(preview.sample.columns) == list(loaded.frame.columns)
    profiles = {item.name: item for item in preview.columns}
    assert profiles["Customer ID"].detected_type == "text"
    assert profiles["Customer ID"].stored_type == "string"
    assert profiles["Postal Code"].detected_type == "text"
    assert profiles["Order Date"].detected_type == "date"
    assert profiles["Sales"].detected_type == "number"
    assert profiles["Order Date"].missing_count == 1
    pd.testing.assert_frame_equal(loaded.frame, before)
    assert source.getvalue() == payload


def test_automatic_mapping_suggestions_follow_schema_aliases() -> None:
    assignments = initial_assignments(
        ["Invoice Number", "Purchase Date", "Revenue", "Internal Notes"]
    )
    assert accepted_mapping(assignments) == {
        "Invoice Number": "order_id",
        "Purchase Date": "order_date",
        "Revenue": "sales",
    }
    notes = assignments[-1]
    assert notes.canonical_field is None
    assert notes.suggested_field is None


def test_manual_mapping_can_assign_and_clear_a_column() -> None:
    assignments = initial_assignments(["Order Date", "Revenue", "Notes"])
    assigned = apply_assignment(assignments, "Notes", "quantity", confirmed=True)
    assert assigned.message is None
    assert accepted_mapping(assigned.assignments)["Notes"] == "quantity"
    cleared = apply_assignment(assigned.assignments, "Revenue", None, confirmed=False)
    assert "sales" not in accepted_mapping(cleared.assignments)
    report = review_upload(
        pd.DataFrame({"Order Date": ["2016-01-01"], "Revenue": ["5"], "Notes": ["2"]}),
        cleared.assignments,
    )
    assert report.mandatory_gaps == ("sales",)
    assert not report.ready


def test_missing_mandatory_fields_are_reported() -> None:
    frame = pd.DataFrame({"Invoice Number": ["A-1"]})
    report = review_upload(frame, initial_assignments(frame.columns))
    assert report.mandatory_gaps == ("order_date", "sales")
    assert report.canonical_frame is None
    assert not report.ready
    assert "order_date" in report.guidance
    assert "sales" in report.guidance


def test_ambiguous_mapping_waits_for_confirmation() -> None:
    frame = pd.DataFrame({"Date": ["2016-01-04"], "Sales": ["8"]})
    assignments = initial_assignments(frame.columns)
    date_column = assignments[0]
    assert date_column.ambiguous_fields == ("order_date", "ship_date")
    assert date_column.canonical_field is None
    selected = apply_assignment(assignments, "Date", "order_date", confirmed=False)
    assert accepted_mapping(selected.assignments) == {"Sales": "sales"}
    waiting = review_upload(frame, selected.assignments)
    assert any(message.code == "ambiguous_unconfirmed" for message in waiting.messages)
    assert not waiting.ready
    confirmed = apply_assignment(selected.assignments, "Date", "order_date", confirmed=True)
    ready = review_upload(frame, confirmed.assignments)
    assert ready.ready
    assert ready.canonical_frame is not None
    assert ready.canonical_frame.loc[0, "order_date"] is not pd.NaT


def test_duplicate_mapping_is_blocked_and_reported() -> None:
    assignments = initial_assignments(["Sales", "Revenue", "Order Date"])
    first = apply_assignment(assignments, "Sales", "sales", confirmed=True)
    second = apply_assignment(first.assignments, "Revenue", "sales", confirmed=True)
    assert second.message is not None
    assert "already mapped" in second.message
    assert "Revenue" not in accepted_mapping(second.assignments)
    forced = (
        ColumnAssignment("Sales", "sales", "sales", (), None, True),
        ColumnAssignment("Revenue", "sales", "sales", (), None, True),
        ColumnAssignment("Order Date", "order_date", "order_date", (), None, True),
    )
    report = review_upload(
        pd.DataFrame({"Sales": ["10"], "Revenue": ["10"], "Order Date": ["2016-01-01"]}),
        forced,
    )
    assert any(message.code == "duplicate_mapping" for message in report.messages)
    assert report.canonical_frame is None
    assert not report.ready


def test_successful_validation_keeps_identifier_text() -> None:
    frame = _orders().drop(columns=["Internal Notes"])
    before = frame.copy()
    report = review_upload(frame, initial_assignments(frame.columns))
    assert report.ready
    assert report.valid_count == 2
    assert report.error_count == 0
    assert report.canonical_frame is not None
    assert report.canonical_frame.loc[0, "postal_code"] == "05408"
    pd.testing.assert_frame_equal(frame, before)


def test_invalid_values_are_kept_and_counted() -> None:
    frame = pd.DataFrame(
        {"order_date": ["2016-01-01", "2016-01-02"], "sales": ["10", "n/a"]}
    )
    before = frame.copy()
    report = review_upload(frame, initial_assignments(frame.columns))
    assert not report.ready
    assert report.valid_count == 1
    assert report.error_count == 1
    assert report.error_rows.iloc[0]["sales"] == "n/a"
    assert len(report.valid_rows) + len(report.error_rows) == len(frame)
    assert any(message.code == "invalid_number" for message in report.messages)
    pd.testing.assert_frame_equal(frame, before)


def test_optional_fields_and_unused_columns_can_stay_unmapped() -> None:
    frame = _orders()
    assignments = initial_assignments(frame.columns)
    assert accepted_mapping(assignments).keys() == {"Order Date", "Sales", "Postal Code"}
    report = review_upload(frame, assignments)
    assert report.ready
    assert report.canonical_frame is not None
    assert "Internal Notes" not in report.canonical_frame.columns
    assert "profit" not in report.canonical_frame.columns
    assert any(message.level == "info" and message.code == "optional_unmapped" for message in report.messages)
    assert any(message.level == "info" and message.code == "conditional_unmapped" for message in report.messages)
    assert any(message.code == "unknown_columns" and "Internal Notes" in message.message for message in report.messages)
    assert all(message.level != "error" for message in report.messages)


def _ambiguous_superstore_date() -> pd.DataFrame:
    return pd.DataFrame({"Order Date": ["11/8/2016"], "Sales": ["261.96"]})


def test_superstore_style_date_uses_month_first_format() -> None:
    frame = _ambiguous_superstore_date()
    before = frame.copy()
    report = review_upload(frame, initial_assignments(frame.columns), date_format="%m/%d/%Y")
    assert report.ready
    assert report.date_warning is None
    assert str(report.canonical_frame.loc[0, "order_date"].date()) == "2016-11-08"
    assert report.date_preview.loc[0, "Interpreted date"] == "2016-11-08"
    assert report.date_preview.loc[0, "Result"] == "Interpreted"
    pd.testing.assert_frame_equal(frame, before)


def test_day_first_format_reads_the_other_calendar_date() -> None:
    frame = _ambiguous_superstore_date()
    report = review_upload(frame, initial_assignments(frame.columns), date_format="%d/%m/%Y")
    assert report.ready
    assert str(report.canonical_frame.loc[0, "order_date"].date()) == "2016-08-11"
    assert report.date_preview.loc[0, "Interpreted date"] == "2016-08-11"


def test_iso_dates_parse_automatically_and_with_the_iso_format() -> None:
    frame = pd.DataFrame({"Order Date": ["2016-11-08"], "Sales": ["10"]})
    assignments = initial_assignments(frame.columns)
    automatic = review_upload(frame, assignments)
    explicit = review_upload(frame, assignments, date_format="%Y-%m-%d")
    assert automatic.ready
    assert explicit.ready
    assert str(automatic.canonical_frame.loc[0, "order_date"].date()) == "2016-11-08"
    assert str(explicit.canonical_frame.loc[0, "order_date"].date()) == "2016-11-08"


def test_ambiguous_dates_stay_unparsed_without_a_format() -> None:
    frame = _ambiguous_superstore_date()
    before = frame.copy()
    report = review_upload(frame, initial_assignments(frame.columns))
    assert not report.ready
    assert report.row_count == 1
    assert report.error_count == 1
    assert report.date_warning is not None
    assert "not guessed" in report.date_warning
    assert report.date_preview.loc[0, "Original value"] == "11/8/2016"
    assert report.date_preview.loc[0, "Result"] == "Ambiguous"
    assert report.date_preview.loc[0, "Interpreted date"] == ""
    pd.testing.assert_frame_equal(frame, before)
