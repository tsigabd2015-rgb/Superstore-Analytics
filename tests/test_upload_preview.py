"""Upload, mapping, validation, and preview workflow. The public pages stay separate."""

from __future__ import annotations

from tests.optional_sample import optional_cleaned_sample
import hashlib
from pathlib import Path

import pandas as pd
import pytest
from openpyxl import Workbook
from streamlit.testing.v1 import AppTest

from dashboard.components.sidebar import PUBLIC_NAVIGATION
from dashboard.pages import PUBLIC_PAGES
from dashboard.state import PENDING_PUBLICATION_KEY
from src.data.file_loader import FileLoadError, load_table
from src.data.quality import export_validation_report

APP = Path(__file__).resolve().parents[1] / "dashboard" / "legacy_pages" / "data_upload.py"
PAGES = Path(__file__).resolve().parents[1] / "dashboard" / "pages"


def test_public_navigation_stays_at_seven_sections() -> None:
    assert tuple(PUBLIC_PAGES) == PUBLIC_NAVIGATION
    assert len(PUBLIC_NAVIGATION) == 7
    names = {path.name for path in PAGES.glob("*.py")}
    assert "upload_page.py" not in names
    assert "data_upload.py" not in names


def test_csv_and_xlsx_preview_keep_the_source_file(tmp_path: Path) -> None:
    workbook_path = tmp_path / "orders.xlsx"
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Sales"
    sheet.append(["Order Date", "Sales", "Postal Code"])
    sheet.append(["2026-01-05", "10", "05408"])
    workbook.save(workbook_path)
    digest = hashlib.sha256(workbook_path.read_bytes()).hexdigest()
    app = _app()
    app.get("file_uploader")[0].upload("orders.csv", b"Order Date,Sales\n2026-01-05,10\n").run()
    metrics = _metrics(app)
    assert metrics["Format"] == "CSV"
    assert metrics["Rows"] == "1"
    assert "B" in metrics["File size"]
    _continue(app, 2)
    _click(app, "Validate dataset")
    assert _report(app).ready
    assert _report(app).canonical_frame.loc[0, "sales"] == 10
    app.get("file_uploader")[0].upload(
        "orders.xlsx",
        workbook_path.read_bytes(),
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    ).run()
    assert _metrics(app)["Format"] == "XLSX"
    assert hashlib.sha256(workbook_path.read_bytes()).hexdigest() == digest
    before = app.session_state["loaded"].frame.copy()
    _continue(app, 2)
    _click(app, "Validate dataset")
    assert app.session_state["loaded"].frame.loc[0, "Postal Code"] == "05408"
    pd.testing.assert_frame_equal(app.session_state["loaded"].frame, before)


def test_xls_and_unsupported_files_explain_the_problem(tmp_path: Path) -> None:
    app = _app()
    assert _visible(app, "CSV is supported")
    assert _visible(app, "Excel .xlsx is supported when openpyxl is installed")
    assert _visible(app, "Excel .xls needs xlrd 2.0.1 or newer and is not available in this environment")
    app.get("file_uploader")[0].upload("legacy.xls", b"not-an-xls").run()
    assert not app.exception
    assert _visible(app, "xls") or _visible(app, "Excel")
    notes = tmp_path / "notes.txt"
    notes.write_text("Order Date,Sales\n2026-01-05,10\n", encoding="utf-8")
    with pytest.raises(FileLoadError) as unsupported:
        load_table(notes)
    assert unsupported.value.code == "unsupported_extension"
    assert "Unsupported" in str(unsupported.value)
    app.get("file_uploader")[0].upload("empty.csv", b"\n").run()
    assert _visible(app, "empty")
    app.get("file_uploader")[0].upload("blank.csv", b"Order Date,,Sales\n2026-01-05,x,10\n").run()
    assert _visible(app, "blank column")


def test_ambiguous_dates_wait_for_an_explicit_format() -> None:
    app = _app()
    app.get("file_uploader")[0].upload("dates.csv", b"Order Date,Sales\n02/03/2016,5\n").run()
    _continue(app, 2)
    _click(app, "Validate dataset")
    assert _report(app).ready is False
    assert "ambiguous_order_date" in _rules(app)
    _choose_date(app, "MM/DD/YYYY")
    assert _report(app).ready
    assert str(_report(app).canonical_frame.loc[0, "order_date"].date()) == "2016-02-03"
    assert app.session_state["loaded"].frame.loc[0, "Order Date"] == "02/03/2016"
    _choose_date(app, "DD/MM/YYYY")
    assert str(_report(app).canonical_frame.loc[0, "order_date"].date()) == "2016-03-02"


@optional_cleaned_sample
def test_blocking_errors_warnings_notices_and_restore() -> None:
    app = _app()
    app.session_state["active_dataset"] = "sample-superstore"
    app.get("file_uploader")[0].upload("bad.csv", b"Order Date,Sales\n2026-01-05,n/a\n").run()
    _continue(app, 2)
    _click(app, "Validate dataset")
    assert _report(app).ready is False
    assert "invalid_sales" in _rules(app)
    _continue(app, 2)
    assert _visible(app, "blocking errors")
    assert not any(button.label == "Publish for the next phase" for button in app.button)
    assert app.session_state[PENDING_PUBLICATION_KEY] is None
    assert app.session_state["active_dataset"] == "sample-superstore"

    app.get("file_uploader")[0].upload("warn.csv", b"Order Date,Sales\n2026-01-05,-2\n").run()
    _continue(app, 2)
    _click(app, "Validate dataset")
    assert "negative_sales" in _rules(app)
    assert _report(app).ready is False
    quality = app.session_state["quality_result"]
    assert quality.valid_row_count == 0
    assert len(quality.canonical_frame) == 1
    assert _metrics(app)["Rows without warnings or errors"] == "0"
    assert _visible(app, "Warning rows remain in the canonical dataset.")
    assert _visible(app, "Error rows also remain in the uploaded data but block publication.")
    assert _visible(app, "No rows are silently removed.")
    assert "valid_rows" in export_validation_report(quality).summary_csv
    exported = export_validation_report(app.session_state["quality_result"])
    assert "negative_sales" in exported.issues_csv
    assert "WARNING" in exported.issues_csv
    assert any(button.label == "Download validation issues" for button in app.download_button)
    _continue(app, 2)
    _click(app, "Publish for the next phase")
    assert app.session_state[PENDING_PUBLICATION_KEY] is None
    next(box for box in app.checkbox if "reviewed the warnings" in box.label).set_value(True).run()
    _click(app, "Publish for the next phase")
    pending = app.session_state[PENDING_PUBLICATION_KEY]
    assert pending is not None
    assert pending.row_count == 1
    assert pending.warnings_accepted
    active = app.session_state["active_dataset"]
    assert active.kind == "retailer"
    assert active.row_count == 1
    assert active.source_name == "warn.csv"
    _click(app, "Restore Sample Superstore")
    assert app.session_state[PENDING_PUBLICATION_KEY] is None
    restored = app.session_state["active_dataset"]
    assert restored.kind == "sample"
    assert restored.row_count == 9994
    assert _visible(app, "Sample Superstore")

    app.get("file_uploader")[0].upload("info.csv", b"Order Date,Sales\n2026-01-05,0\n").run()
    _continue(app, 2)
    _click(app, "Validate dataset")
    assert "zero_sales" in _rules(app)
    assert _report(app).ready
    _continue(app, 2)
    _click(app, "Publish for the next phase")
    assert app.session_state[PENDING_PUBLICATION_KEY].row_count == 1
    published = app.session_state["active_dataset"]
    assert published.kind == "retailer"
    assert published.row_count == 1
    assert published.source_name == "info.csv"


def _app() -> AppTest:
    app = AppTest.from_file(str(APP), default_timeout=60)
    app.run()
    assert not app.exception
    return app


def _continue(app: AppTest, times: int) -> None:
    for _ in range(times):
        _click(app, "Continue")


def _click(app: AppTest, label: str) -> None:
    next(button for button in app.button if button.label == label).click().run()
    assert not app.exception


def _choose_date(app: AppTest, label: str) -> None:
    next(box for box in app.selectbox if box.label == "Date format").set_value(label).run()


def _metrics(app: AppTest) -> dict[str, str]:
    return {metric.label: str(metric.value) for metric in app.metric}


def _report(app: AppTest):
    report = app.session_state["validation_report"]
    assert report is not None
    return report


def _rules(app: AppTest) -> set[str]:
    return {issue.rule_id for issue in app.session_state["quality_result"].issues}


def _visible(app: AppTest, text: str) -> bool:
    chunks = [str(item.value) for item in list(app.markdown) + list(app.info) + list(app.caption) + list(app.warning) + list(app.error)]
    return any(text in chunk for chunk in chunks)
