"""Acceptance checks for the retail upload workflow.

These tests read the original Superstore file and temporary uploads. They do
not write project datasets.
"""

from __future__ import annotations

import hashlib
from decimal import Decimal
from io import BytesIO
from pathlib import Path

import pandas as pd
import pytest
from openpyxl import Workbook
from streamlit.testing.v1 import AppTest

from src.data.file_loader import FileLoadError, load_table
from src.data.upload_workflow import (
    accepted_mapping,
    apply_assignment,
    initial_assignments,
    review_upload,
)
from tests.optional_sample import optional_raw_sample

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "superstore.csv"
APP = ROOT / "dashboard" / "legacy_pages" / "data_upload.py"
DATE_FORMAT = "%m/%d/%Y"
EXPECTED_SUPERSTORE = {
    "Order ID": "order_id",
    "Order Date": "order_date",
    "Ship Date": "ship_date",
    "Ship Mode": "ship_mode",
    "Customer ID": "customer_id",
    "Customer Name": "customer_name",
    "Segment": "segment",
    "Country": "country",
    "City": "city",
    "State": "state",
    "Postal Code": "postal_code",
    "Region": "region",
    "Product ID": "product_id",
    "Product Name": "product_name",
    "Category": "category",
    "Sub-Category": "sub_category",
    "Sales": "sales",
    "Quantity": "quantity",
    "Discount": "discount",
    "Profit": "profit",
}


def _hashes(paths: list[Path]) -> dict[str, str]:
    return {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}


def _protected_files() -> list[Path]:
    data_files = [path for path in (ROOT / "data").rglob("*") if path.is_file()]
    report_files = [path for path in (ROOT / "reports").rglob("*") if path.is_file()]
    return sorted(data_files + report_files)


@optional_raw_sample
def test_superstore_maps_and_validates_with_source_date_format() -> None:
    original = RAW.read_bytes()
    protected = _hashes(_protected_files())
    loaded = load_table(RAW)
    assert loaded.file_format == "csv"
    assert len(loaded.frame) == 9994
    assert len(loaded.frame.columns) == 21
    assignments = initial_assignments(list(loaded.frame.columns))
    assert accepted_mapping(assignments) == EXPECTED_SUPERSTORE
    assert all(item.source_column != "Row ID" or item.accepted_field is None for item in assignments)
    default = review_upload(loaded.frame, assignments)
    assert not default.ready
    assert default.row_count == 9994
    assert default.valid_count + default.error_count == 9994
    assert default.error_count == 4929
    assert any(message.code == "invalid_date" for message in default.messages)
    report = review_upload(loaded.frame, assignments, date_format=DATE_FORMAT)
    assert report.ready
    assert report.row_count == 9994
    assert report.valid_count == 9994
    assert report.error_count == 0
    assert report.canonical_frame is not None
    assert report.mandatory_gaps == ()
    assert all(message.level != "error" for message in report.messages)
    canonical = report.canonical_frame
    source = loaded.frame
    pd.testing.assert_series_equal(
        canonical["order_date"],
        pd.to_datetime(source["Order Date"], format=DATE_FORMAT),
        check_names=False,
    )
    pd.testing.assert_series_equal(
        canonical["ship_date"],
        pd.to_datetime(source["Ship Date"], format=DATE_FORMAT),
        check_names=False,
    )
    for source_name, field_name in (
        ("Sales", "sales"),
        ("Quantity", "quantity"),
        ("Discount", "discount"),
        ("Profit", "profit"),
    ):
        expected = source[source_name].map(lambda value: float(Decimal(value)))
        pd.testing.assert_series_equal(
            canonical[field_name].astype(float),
            pd.Series(expected.to_numpy(), index=canonical.index),
            check_names=False,
            check_dtype=False,
        )
    for source_name, field_name in (
        ("Order ID", "order_id"),
        ("Customer ID", "customer_id"),
        ("Product ID", "product_id"),
        ("Postal Code", "postal_code"),
    ):
        pd.testing.assert_series_equal(
            canonical[field_name].astype("string"),
            source[source_name].astype("string"),
            check_names=False,
        )
    assert str(canonical.loc[0, "order_date"].date()) == "2016-11-08"
    assert canonical.loc[0, "sales"] == pytest.approx(261.96)
    assert RAW.read_bytes() == original
    assert _hashes(_protected_files()) == protected


def test_alternate_retailer_columns_can_be_mapped_manually(tmp_path: Path) -> None:
    path = tmp_path / "other_retailer.csv"
    path.write_text(
        "Invoice Number,Transaction Date,Revenue,Client Code,Product Group\n"
        "INV001,2026-01-05,450,C001,Grocery\n"
        "INV002,2026-01-06,780,C002,Electronics\n"
        "INV003,2026-01-07,320,C001,Grocery\n",
        encoding="utf-8",
        newline="\n",
    )
    loaded = load_table(path)
    assert len(loaded.frame) == 3
    assignments = initial_assignments(list(loaded.frame.columns))
    assert accepted_mapping(assignments) == {
        "Invoice Number": "order_id",
        "Transaction Date": "order_date",
        "Revenue": "sales",
        "Client Code": "customer_id",
        "Product Group": "category",
    }
    changed = apply_assignment(assignments, "Product Group", "sub_category", confirmed=True)
    assert changed.message is None
    restored = apply_assignment(changed.assignments, "Product Group", "category", confirmed=True)
    assert accepted_mapping(restored.assignments) == {
        "Invoice Number": "order_id",
        "Transaction Date": "order_date",
        "Revenue": "sales",
        "Client Code": "customer_id",
        "Product Group": "category",
    }
    report = review_upload(loaded.frame, restored.assignments)
    assert report.ready
    assert report.row_count == 3
    assert report.error_count == 0
    assert report.canonical_frame is not None
    assert list(report.canonical_frame["order_id"]) == ["INV001", "INV002", "INV003"]
    assert "Ship Mode" not in loaded.frame.columns
    assert "profit" not in report.canonical_frame.columns


def test_quality_errors_keep_rows_and_optional_gaps_remain_usable(tmp_path: Path) -> None:
    missing_date = pd.DataFrame({"Sales": ["10", "12"]})
    date_report = review_upload(missing_date, initial_assignments(missing_date.columns))
    assert "order_date" in date_report.mandatory_gaps
    assert date_report.canonical_frame is None
    assert len(missing_date) == 2

    missing_sales = pd.DataFrame({"Order Date": ["2026-01-05", "2026-01-06"]})
    sales_report = review_upload(missing_sales, initial_assignments(missing_sales.columns))
    assert sales_report.mandatory_gaps == ("sales",)
    assert not sales_report.ready

    invalid = pd.DataFrame(
        {"Order Date": ["yesterday", "2026-01-05"], "Sales": ["10", "n/a"]}
    )
    invalid_report = review_upload(invalid, initial_assignments(invalid.columns))
    assert not invalid_report.ready
    assert invalid_report.row_count == 2
    assert invalid_report.valid_count == 0
    assert invalid_report.error_count == 2
    assert len(invalid_report.valid_rows) + len(invalid_report.error_rows) == 2
    assert {message.code for message in invalid_report.messages if message.level == "error"} >= {
        "invalid_date",
        "invalid_number",
    }

    optional = pd.DataFrame({"Order Date": ["2026-01-05"], "Sales": ["15"]})
    optional_report = review_upload(optional, initial_assignments(optional.columns))
    assert optional_report.ready
    assert "customer_id" not in optional_report.canonical_frame.columns
    assert any(message.code == "optional_unmapped" and "customer_id" in message.message for message in optional_report.messages)

    ambiguous = initial_assignments(["Amount", "Order Date"])
    assert ambiguous[0].ambiguous_fields == ("sales", "cost")
    assert ambiguous[0].canonical_field is None
    waiting = apply_assignment(ambiguous, "Amount", "sales", confirmed=False)
    waiting_report = review_upload(
        pd.DataFrame({"Amount": ["20"], "Order Date": ["2026-01-05"]}),
        waiting.assignments,
    )
    assert any(message.code == "ambiguous_unconfirmed" for message in waiting_report.messages)
    assert not waiting_report.ready
    confirmed = apply_assignment(waiting.assignments, "Amount", "sales", confirmed=True)
    confirmed_report = review_upload(
        pd.DataFrame({"Amount": ["20"], "Order Date": ["2026-01-05"]}),
        confirmed.assignments,
    )
    assert confirmed_report.ready

    duplicate = tmp_path / "duplicate.csv"
    duplicate.write_text("Order Date,Sales,Sales\n2026-01-05,10,10\n", encoding="utf-8")
    with pytest.raises(FileLoadError) as duplicate_error:
        load_table(duplicate)
    assert duplicate_error.value.code == "duplicate_columns"
    assert "Sales" in str(duplicate_error.value)

    empty = tmp_path / "empty.csv"
    empty.write_bytes(b"")
    with pytest.raises(FileLoadError) as empty_error:
        load_table(empty)
    assert empty_error.value.code == "empty_file"


def test_streamlit_upload_page_loads_csv_and_xlsx(tmp_path: Path) -> None:
    workbook_path = tmp_path / "orders.xlsx"
    workbook = Workbook()
    sales = workbook.active
    sales.title = "Sales"
    sales.append(["Order Date", "Sales"])
    sales.append(["2026-01-05", "10"])
    sales.append(["2026-01-06", "12"])
    returns = workbook.create_sheet("Returns")
    returns.append(["Order Date", "Sales"])
    returns.append(["2026-02-01", "3"])
    workbook.save(workbook_path)

    app = AppTest.from_file(str(APP), default_timeout=60)
    app.run()
    assert not app.exception
    assert any("Data Upload" in str(item.value) for item in app.markdown)
    app.get("file_uploader")[0].upload("orders.csv", b"Order Date,Sales\n2026-01-05,10\n").run()
    metrics = {metric.label: str(metric.value) for metric in app.metric}
    assert metrics["Format"] == "CSV"
    assert metrics["Rows"] == "1"
    assert metrics["Columns"] == "2"

    app.get("file_uploader")[0].upload(
        "orders.xlsx",
        workbook_path.read_bytes(),
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    ).run()
    metrics = {metric.label: str(metric.value) for metric in app.metric}
    assert metrics["Format"] == "XLSX"
    assert metrics["Worksheet"] == "Sales"
    assert metrics["Rows"] == "2"
    next(box for box in app.selectbox if box.label == "Worksheet").set_value("Returns").run()
    metrics = {metric.label: str(metric.value) for metric in app.metric}
    assert metrics["Worksheet"] == "Returns"
    assert metrics["Rows"] == "1"


def test_mapping_changes_do_not_reload_and_validation_follows_the_mapping(monkeypatch: pytest.MonkeyPatch) -> None:
    import dashboard.upload_page as upload_page

    calls = {"load": 0}
    original = upload_page.load_table

    def counting(*args: object, **kwargs: object) -> object:
        calls["load"] += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(upload_page, "load_table", counting)
    app = AppTest.from_file(str(APP), default_timeout=60)
    app.run()
    app.get("file_uploader")[0].upload(
        "orders.csv",
        b"Order Date,Sales,Notes\n2026-01-05,10,keep\n",
    ).run()
    assert calls["load"] == 1
    next(button for button in app.button if button.label == "Continue").click().run()
    notes = next(box for box in app.selectbox if box.label == "Canonical field for Notes")
    notes.set_value("customer_name").run()
    assert calls["load"] == 1
    assert notes.value == "customer_name"
    next(button for button in app.button if button.label == "Continue").click().run()
    next(button for button in app.button if button.label == "Validate dataset").click().run()
    assert {metric.label: str(metric.value) for metric in app.metric}["Rows without warnings or errors"] == "1"
    next(button for button in app.button if button.label == "Back").click().run()
    sales = next(box for box in app.selectbox if box.label == "Canonical field for Sales")
    sales.set_value("Leave unmapped").run()
    assert calls["load"] == 1
    next(button for button in app.button if button.label == "Continue").click().run()
    assert "Rows without warnings or errors" not in {metric.label for metric in app.metric}
    next(button for button in app.button if button.label == "Validate dataset").click().run()
    assert any(message.value and "sales" in str(message.value) for message in app.error)
    assert {metric.label: str(metric.value) for metric in app.metric}["Uploaded rows"] == "1"


def test_date_format_change_refreshes_validation_without_reloading(monkeypatch: pytest.MonkeyPatch) -> None:
    import dashboard.upload_page as upload_page

    calls = {"load": 0}
    original = upload_page.load_table

    def counting(*args: object, **kwargs: object) -> object:
        calls["load"] += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(upload_page, "load_table", counting)
    app = AppTest.from_file(str(APP), default_timeout=60)
    app.run()
    app.get("file_uploader")[0].upload(
        "orders.csv",
        b"Order Date,Sales\n11/8/2016,261.96\n",
    ).run()
    for _ in range(2):
        next(button for button in app.button if button.label == "Continue").click().run()
    _choose_date_format(app, "MM/DD/YYYY")
    assert calls["load"] == 1
    assert _preview_contains(app, "2016-11-08")
    assert {metric.label: str(metric.value) for metric in app.metric}["Rows without warnings or errors"] == "1"
    _choose_date_format(app, "DD/MM/YYYY")
    assert calls["load"] == 1
    assert _preview_contains(app, "2016-08-11")
    _choose_date_format(app, "Automatic (unambiguous dates only)")
    assert calls["load"] == 1
    messages = list(app.warning) + list(app.error)
    assert any(item.value and "not guessed" in str(item.value) for item in messages)
    assert {metric.label: str(metric.value) for metric in app.metric}["Rows with errors"] == "1"


def _choose_date_format(app: AppTest, label: str) -> None:
    next(box for box in app.selectbox if box.label == "Date format").set_value(label).run()


def _preview_contains(app: AppTest, text: str) -> bool:
    return any(text in element.value.to_string() for element in app.dataframe if hasattr(element.value, "to_string"))
