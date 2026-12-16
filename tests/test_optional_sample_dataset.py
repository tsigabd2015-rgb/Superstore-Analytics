"""Startup and upload when the Sample Superstore file is present or absent."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

from openpyxl import Workbook
from streamlit.testing.v1 import AppTest

from tests.optional_sample import optional_cleaned_sample

APP = Path(__file__).resolve().parents[1] / "dashboard" / "app.py"
CSV_UPLOAD = b"Order Date,Sales\n2026-02-01,15\n2026-02-10,5\n"
MISSING_SAMPLE = "The Sample Superstore dataset is not available"
NO_SUBSTITUTE = "No substitute dataset was loaded"
DEMO_HINT = "data/demo/synthetic_retail_demo.csv"


@optional_cleaned_sample
def test_app_starts_when_the_sample_dataset_exists() -> None:
    app = AppTest.from_file(str(APP), default_timeout=180)
    app.run()
    assert not app.exception
    dataset = app.session_state["active_dataset"]
    assert dataset.row_count == 9994
    assert dataset.source_name == "superstore_cleaned.csv"
    assert dataset.kind == "sample"
    assert _visible(app, "Active dataset: Sample Superstore")
    assert not _visible(app, MISSING_SAMPLE)
    assert not _visible(app, NO_SUBSTITUTE)
    assert any(button.label == "Upload retailer data" for button in app.button)


def test_app_starts_when_the_sample_dataset_is_missing(monkeypatch, tmp_path: Path) -> None:
    hidden = _hide_sample(monkeypatch, tmp_path)
    app = AppTest.from_file(str(APP), default_timeout=180)
    app.run()
    assert not app.exception
    assert app.session_state.get("active_dataset") is None
    assert _visible(app, MISSING_SAMPLE)
    assert _visible(app, NO_SUBSTITUTE)
    assert _visible(app, DEMO_HINT)
    assert _visible(app, "Upload retailer data")
    _click(app, "Open Data Upload")
    assert app.get("file_uploader")
    _click(app, "Back to the seven sections")
    _click(app, "Upload retailer data")
    assert app.get("file_uploader")
    assert _visible(app, "CSV is supported")
    assert app.session_state.get("active_dataset") is None
    assert not hidden.is_file()


def test_csv_upload_succeeds_without_the_sample_dataset(monkeypatch, tmp_path: Path) -> None:
    hidden = _hide_sample(monkeypatch, tmp_path)
    assert not hidden.is_file()
    app = AppTest.from_file(str(APP), default_timeout=180)
    other = AppTest.from_file(str(APP), default_timeout=180)
    app.run()
    other.run()
    assert not app.exception and not other.exception
    assert app.session_state.get("active_dataset") is None
    assert other.session_state.get("active_dataset") is None
    _publish(app, "sales_2026.csv", CSV_UPLOAD)
    dataset = app.session_state["active_dataset"]
    assert dataset.kind == "retailer"
    assert dataset.source_name == "sales_2026.csv"
    assert dataset.row_count == 2
    assert float(dataset.frame["sales"].sum()) == 20.0
    assert dataset.source_name != "superstore_cleaned.csv"
    other.run()
    assert other.session_state.get("active_dataset") is None
    assert not hidden.is_file()


def test_xlsx_upload_succeeds_without_the_sample_dataset(monkeypatch, tmp_path: Path) -> None:
    hidden = _hide_sample(monkeypatch, tmp_path)
    assert not hidden.is_file()
    app = AppTest.from_file(str(APP), default_timeout=180)
    app.run()
    assert not app.exception
    assert app.session_state.get("active_dataset") is None
    _publish(app, "sales_2026.xlsx", _workbook())
    dataset = app.session_state["active_dataset"]
    assert dataset.kind == "retailer"
    assert dataset.source_name == "sales_2026.xlsx"
    assert dataset.row_count == 2
    assert float(dataset.frame["sales"].sum()) == 50.0
    assert dataset.source_name != "superstore_cleaned.csv"
    assert not hidden.is_file()


@optional_cleaned_sample
def test_upload_replaces_the_sample_and_restore_brings_it_back() -> None:
    app = AppTest.from_file(str(APP), default_timeout=180)
    app.run()
    assert not app.exception
    assert app.session_state["active_dataset"].row_count == 9994
    _publish(app, "sales_2026.csv", CSV_UPLOAD)
    dataset = app.session_state["active_dataset"]
    assert dataset.kind == "retailer"
    assert dataset.row_count == 2
    assert float(dataset.frame["sales"].sum()) == 20.0
    assert 9994 != dataset.row_count
    _click(app, "Restore Sample Superstore")
    restored = app.session_state["active_dataset"]
    assert restored.kind == "sample"
    assert restored.row_count == 9994
    assert restored.source_name == "superstore_cleaned.csv"
    assert float(restored.frame["sales"].sum()) != 20.0


def _hide_sample(monkeypatch, tmp_path: Path) -> Path:
    missing = tmp_path / "not-the-sample.csv"
    monkeypatch.setattr("dashboard.canonical_loader.default_cleaned_path", lambda: missing)
    return missing


def _workbook() -> bytes:
    book = Workbook()
    sheet = book.active
    sheet.append(["Order Date", "Sales"])
    sheet.append(["2026-03-01", 40])
    sheet.append(["2026-03-02", 10])
    buffer = BytesIO()
    book.save(buffer)
    return buffer.getvalue()


def _publish(app: AppTest, name: str, payload: bytes) -> None:
    _click(app, "Upload retailer data")
    app.get("file_uploader")[0].upload(name, payload).run()
    assert not app.exception
    _continue(app, 2)
    _click(app, "Validate dataset")
    _continue(app, 2)
    _click(app, "Publish for the next phase")


def _click(app: AppTest, label: str) -> None:
    next(button for button in app.button if button.label == label).click().run()
    assert not app.exception


def _continue(app: AppTest, times: int) -> None:
    for _ in range(times):
        _click(app, "Continue")


def _visible(app: AppTest, text: str) -> bool:
    chunks: list[str] = []
    for group in (app.markdown, app.info, app.warning, app.error, app.success, app.caption, app.button):
        chunks.extend(str(getattr(item, "value", None) or getattr(item, "label", "")) for item in group)
    return text in "\n".join(chunks)
