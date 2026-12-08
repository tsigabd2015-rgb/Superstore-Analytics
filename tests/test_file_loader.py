"""Tests for CSV and Excel ingestion."""

from __future__ import annotations

import importlib.util
from datetime import date
from io import BytesIO

import pytest
from openpyxl import Workbook

from src.data.file_loader import FileLoadError, list_worksheets, load_table
from src.data.schema import suggest_column_mapping, validate_mapping, validate_upload


def _write_orders(path) -> bytes:
    text = (
        "Customer ID,Postal Code,Order Date,Sales\n"
        "00010,05408,2016-11-08,12.50\n"
        "\n"
        "AB-2,01841,2017-01-03,4\n"
    )
    path.write_text(text, encoding="utf-8", newline="\n")
    return path.read_bytes()


def test_valid_csv_preserves_columns_rows_and_identifier_text(tmp_path) -> None:
    path = tmp_path / "Orders.CSV"
    original = _write_orders(path)
    buffer = BytesIO(original)
    buffer.name = path.name
    loaded = load_table(buffer)
    assert buffer.tell() == 0
    assert path.read_bytes() == original
    frame = loaded.frame
    assert list(frame.columns) == ["Customer ID", "Postal Code", "Order Date", "Sales"]
    assert len(frame) == 3
    assert frame.iloc[1].tolist() == ["", "", "", ""]
    assert frame.loc[0, "Customer ID"] == "00010"
    assert frame.loc[0, "Postal Code"] == "05408"
    assert frame.loc[2, "Postal Code"] == "01841"
    assert loaded.file_format == "csv"
    assert loaded.sheet_name is None


def test_utf8_bom_header_is_preserved(tmp_path) -> None:
    path = tmp_path / "bom.csv"
    path.write_bytes("Order Date,Sales\n2016-03-01,15\n".encode("utf-8-sig"))
    loaded = load_table(path)
    assert list(loaded.frame.columns) == ["Order Date", "Sales"]
    assert loaded.frame.loc[0, "Sales"] == "15"


def test_xlsx_preserves_text_identifiers_and_reads_dates(tmp_path) -> None:
    path = tmp_path / "orders.xlsx"
    _write_workbook(path)
    original = path.read_bytes()
    loaded = load_table(path)
    assert path.read_bytes() == original
    frame = loaded.frame
    assert loaded.sheet_name == "Sales"
    assert list(frame.columns) == [
        "Order Date",
        "Sales",
        "Postal Code",
        "Customer ID",
        "Store Number",
    ]
    assert len(frame) == 1
    assert frame.loc[0, "Order Date"] == "2016-11-08"
    assert frame.loc[0, "Postal Code"] == "05408"
    assert frame.loc[0, "Customer ID"] == "00010"
    assert frame.loc[0, "Store Number"] == "5408"


def test_excel_worksheets_can_be_listed_and_selected(tmp_path) -> None:
    path = tmp_path / "orders.xlsx"
    _write_workbook(path)
    assert list_worksheets(path) == ("Sales", "Returns")
    by_name = load_table(path, sheet="Returns")
    by_index = load_table(path, sheet=1)
    assert by_name.sheet_name == "Returns"
    assert by_index.sheet_name == "Returns"
    assert by_name.frame.loc[0, "Sales"] == "3"
    assert list(by_index.frame.columns) == ["Order Date", "Sales"]


def test_empty_csv_is_rejected(tmp_path) -> None:
    path = tmp_path / "empty.csv"
    path.write_bytes(b"")
    with pytest.raises(FileLoadError) as caught:
        load_table(path)
    assert caught.value.code == "empty_file"
    path.write_bytes(b"\xef\xbb\xbf \n")
    with pytest.raises(FileLoadError) as caught_bom:
        load_table(path)
    assert caught_bom.value.code == "empty_file"


def test_missing_file_is_rejected(tmp_path) -> None:
    missing = tmp_path / "missing.csv"
    with pytest.raises(FileLoadError) as caught:
        load_table(missing)
    assert caught.value.code == "missing_file"
    assert "missing.csv" in str(caught.value)


def test_unsupported_extension_is_rejected(tmp_path) -> None:
    path = tmp_path / "notes.txt"
    path.write_text("Order Date,Sales\n", encoding="utf-8")
    with pytest.raises(FileLoadError) as caught:
        load_table(path)
    assert caught.value.code == "unsupported_extension"
    assert ".txt" in str(caught.value)


def test_invalid_excel_workbook_is_rejected(tmp_path) -> None:
    path = tmp_path / "broken.xlsx"
    path.write_bytes(b"this is not a workbook")
    with pytest.raises(FileLoadError) as caught:
        load_table(path)
    assert caught.value.code == "invalid_workbook"
    with pytest.raises(FileLoadError) as listed:
        list_worksheets(path)
    assert listed.value.code == "invalid_workbook"


def test_duplicate_column_names_are_rejected(tmp_path) -> None:
    path = tmp_path / "duplicates.csv"
    path.write_text("Order Date,Sales,Sales\n2016-01-01,1,2\n", encoding="utf-8")
    with pytest.raises(FileLoadError) as caught:
        load_table(path)
    assert caught.value.code == "duplicate_columns"
    assert "Sales" in str(caught.value)


def test_xls_without_a_compatible_reader_is_explicit(tmp_path) -> None:
    path = tmp_path / "legacy.xls"
    path.write_bytes(b"not-an-xls")
    with pytest.raises(FileLoadError) as caught:
        load_table(path)
    if importlib.util.find_spec("xlrd") is None:
        assert caught.value.code == "xls_reader_unavailable"
        assert "xlrd" in str(caught.value)
    else:
        assert caught.value.code == "invalid_workbook"


def test_loaded_csv_is_ready_for_schema_mapping(tmp_path) -> None:
    path = tmp_path / "upload.csv"
    path.write_text(
        "Customer ID,Postal Code,Order Date,Sales\n"
        "00010,05408,2016-11-08,12.50\n",
        encoding="utf-8",
        newline="\n",
    )
    loaded = load_table(path)
    suggestion = suggest_column_mapping(list(loaded.frame.columns))
    assert suggestion.ambiguous == ()
    mapping = {item.source_column: item.canonical_field for item in suggestion.accepted}
    assert mapping == {
        "Customer ID": "customer_id",
        "Postal Code": "postal_code",
        "Order Date": "order_date",
        "Sales": "sales",
    }
    assert validate_mapping(mapping, list(loaded.frame.columns)) == ()
    result = validate_upload(loaded.frame, mapping)
    assert result.ok
    assert result.canonical_frame is not None
    assert len(result.canonical_frame) == len(loaded.frame)
    assert result.canonical_frame.loc[0, "customer_id"] == "00010"
    assert result.canonical_frame.loc[0, "postal_code"] == "05408"


def _write_workbook(path) -> None:
    workbook = Workbook()
    sales = workbook.active
    sales.title = "Sales"
    sales["A1"] = "Order Date"
    sales["B1"] = "Sales"
    sales["C1"] = "Postal Code"
    sales["D1"] = "Customer ID"
    sales["E1"] = "Store Number"
    sales["A2"] = date(2016, 11, 8)
    sales["B2"] = "12.50"
    sales["C2"] = "05408"
    sales["D2"] = "00010"
    sales["E2"] = 5408
    returns = workbook.create_sheet("Returns")
    returns["A1"] = "Order Date"
    returns["B1"] = "Sales"
    returns["A2"] = date(2016, 2, 1)
    returns["B2"] = "3"
    workbook.save(path)
