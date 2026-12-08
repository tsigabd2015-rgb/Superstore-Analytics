"""Read customer CSV and Excel uploads into dataframes.

Reading stops at the uploaded table. Column mapping and schema validation stay
in ``src.data.schema``. The source file is only read, and every original column
and row is kept. Identifier text such as ``05408`` is left unchanged; this
module does not add leading zeros when a workbook stored a number.
"""

from __future__ import annotations

import csv
import importlib.util
import logging
import math
import zipfile
from collections import Counter
from dataclasses import dataclass
from datetime import date, datetime
from io import BytesIO, StringIO
from pathlib import Path
from typing import BinaryIO

import pandas as pd

LOGGER = logging.getLogger("superstore.data")

CSV_EXTENSIONS = frozenset({".csv"})
XLSX_EXTENSIONS = frozenset({".xlsx"})
XLS_EXTENSIONS = frozenset({".xls"})
SUPPORTED_EXTENSIONS = CSV_EXTENSIONS | XLSX_EXTENSIONS | XLS_EXTENSIONS
CSV_ENCODINGS = ("utf-8-sig", "cp1252")
XLS_READER = "xlrd"
XLS_MINIMUM = (2, 0)


class FileLoadError(ValueError):
    """Raised when an uploaded retail file cannot be read."""

    def __init__(self, message: str, *, code: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class LoadedTable:
    """An uploaded table that still uses the file's own column names."""

    frame: pd.DataFrame
    source_name: str
    file_format: str
    sheet_name: str | None


def supported_extensions() -> tuple[str, ...]:
    """Return the file extensions this loader accepts."""
    return tuple(sorted(SUPPORTED_EXTENSIONS))


def load_table(
    source: str | Path | BinaryIO,
    *,
    sheet: str | int | None = None,
) -> LoadedTable:
    """Read a CSV or Excel upload without renaming its columns.

    Args:
        source: Filesystem path or a binary file-like object with a filename.
        sheet: Excel worksheet name or zero-based index. The first worksheet
            is used when this is omitted. CSV files have no worksheets.

    Returns:
        The original columns and rows as text, ready for schema mapping.

    Raises:
        FileLoadError: The file is missing, empty, unsupported, unreadable,
            or has duplicate or blank column names.
    """
    data, source_name = _read_source(source)
    extension = _extension(source_name)
    if extension in CSV_EXTENSIONS:
        if sheet is not None:
            raise FileLoadError(
                "CSV files contain one table and do not have worksheets.",
                code="worksheets_not_supported",
            )
        frame = _read_csv(data)
        loaded = LoadedTable(frame, source_name, "csv", None)
    elif extension in XLSX_EXTENSIONS:
        frame, sheet_name = _read_xlsx(data, sheet)
        loaded = LoadedTable(frame, source_name, "xlsx", sheet_name)
    elif extension in XLS_EXTENSIONS:
        frame, sheet_name = _read_xls(data, sheet)
        loaded = LoadedTable(frame, source_name, "xls", sheet_name)
    else:
        supported = ", ".join(supported_extensions())
        suffix = extension or "(none)"
        raise FileLoadError(
            f"Unsupported file extension '{suffix}'. Supported extensions are {supported}.",
            code="unsupported_extension",
        )
    LOGGER.info(
        "Loaded %s rows and %s columns from %s.",
        len(loaded.frame),
        len(loaded.frame.columns),
        source_name or loaded.file_format,
    )
    return loaded


def list_worksheets(source: str | Path | BinaryIO) -> tuple[str, ...]:
    """Return worksheet names in workbook order.

    Args:
        source: Filesystem path or a binary file-like Excel upload.

    Returns:
        Worksheet names from left to right.

    Raises:
        FileLoadError: The file is not a readable Excel workbook.
    """
    data, source_name = _read_source(source)
    extension = _extension(source_name)
    if extension in XLSX_EXTENSIONS:
        return _xlsx_sheet_names(data)
    if extension in XLS_EXTENSIONS:
        return _xls_sheet_names(data)
    raise FileLoadError(
        "Worksheet names are available for Excel workbooks only.",
        code="worksheets_not_supported",
    )


def _read_source(source: str | Path | BinaryIO) -> tuple[bytes, str]:
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists():
            raise FileLoadError(f"File not found: {path}", code="missing_file")
        if not path.is_file():
            raise FileLoadError(f"Path is not a file: {path}", code="invalid_path")
        return path.read_bytes(), path.name

    source_name = _file_like_name(source)
    position = _tell(source)
    payload = source.read()
    if position is not None:
        _seek(source, position)
    if isinstance(payload, str):
        return payload.encode("utf-8"), source_name
    if isinstance(payload, bytearray):
        return bytes(payload), source_name
    if not isinstance(payload, bytes):
        raise FileLoadError(
            "The uploaded file could not be read as bytes.",
            code="unreadable_file",
        )
    return payload, source_name


def _file_like_name(source: BinaryIO) -> str:
    name = getattr(source, "name", "")
    if isinstance(name, bytes):
        name = name.decode("utf-8", errors="replace")
    if not isinstance(name, str):
        return ""
    return Path(name).name


def _tell(source: BinaryIO) -> int | None:
    tell = getattr(source, "tell", None)
    if not callable(tell):
        return None
    try:
        position = tell()
    except (OSError, AttributeError):
        return None
    return position if isinstance(position, int) else None


def _seek(source: BinaryIO, position: int) -> None:
    seek = getattr(source, "seek", None)
    if not callable(seek):
        return
    try:
        seek(position)
    except (OSError, AttributeError):
        return


def _extension(source_name: str) -> str:
    return Path(source_name).suffix.casefold()


def _read_csv(data: bytes) -> pd.DataFrame:
    if not data.strip(b" \t\r\n"):
        raise FileLoadError("The CSV file is empty.", code="empty_file")
    text = _decode_csv(data)
    if not text.strip():
        raise FileLoadError("The CSV file is empty.", code="empty_file")
    rows = list(csv.reader(StringIO(text)))
    if not rows or all(not any(cell.strip() for cell in row) for row in rows):
        raise FileLoadError("The CSV file is empty.", code="empty_file")
    header = rows[0]
    _require_usable_header(header)
    records: list[list[str]] = []
    width = len(header)
    for line_number, row in enumerate(rows[1:], start=2):
        if len(row) > width:
            raise FileLoadError(
                (
                    f"Row {line_number} has {len(row)} values, "
                    f"but the header has {width} columns."
                ),
                code="ragged_row",
            )
        records.append(row + [""] * (width - len(row)))
    return _frame(records, header)


def _decode_csv(data: bytes) -> str:
    for encoding in CSV_ENCODINGS:
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise FileLoadError(
        "The CSV file is not valid UTF-8 or Windows-1252 text.",
        code="encoding",
    )


def _read_xlsx(data: bytes, sheet: str | int | None) -> tuple[pd.DataFrame, str]:
    _require_openpyxl()
    sheet_name, rows = _xlsx_rows(data, sheet)
    return _rows_to_frame(rows), sheet_name


def _xlsx_sheet_names(data: bytes) -> tuple[str, ...]:
    _require_openpyxl()
    from openpyxl import load_workbook
    from openpyxl.utils.exceptions import InvalidFileException

    try:
        workbook = load_workbook(BytesIO(data), read_only=True, data_only=True)
    except (InvalidFileException, zipfile.BadZipFile, OSError, ValueError) as exc:
        raise _invalid_workbook(exc) from exc
    try:
        names = tuple(workbook.sheetnames)
    finally:
        workbook.close()
    if not names:
        raise FileLoadError("The Excel workbook has no worksheets.", code="empty_file")
    return names


def _xlsx_rows(
    data: bytes,
    sheet: str | int | None,
) -> tuple[str, list[list[str]]]:
    from openpyxl import load_workbook
    from openpyxl.utils.exceptions import InvalidFileException

    try:
        workbook = load_workbook(BytesIO(data), read_only=True, data_only=True)
    except (InvalidFileException, zipfile.BadZipFile, OSError, ValueError) as exc:
        raise _invalid_workbook(exc) from exc
    try:
        names = list(workbook.sheetnames)
        if not names:
            raise FileLoadError("The Excel workbook has no worksheets.", code="empty_file")
        sheet_name = _select_sheet(names, sheet)
        worksheet = workbook[sheet_name]
        rows = [
            [_excel_text(value) for value in row]
            for row in worksheet.iter_rows(values_only=True)
        ]
    finally:
        workbook.close()
    return sheet_name, rows


def _read_xls(data: bytes, sheet: str | int | None) -> tuple[pd.DataFrame, str]:
    book = _open_xls(data)
    names = list(book.sheet_names())
    if not names:
        raise FileLoadError("The Excel workbook has no worksheets.", code="empty_file")
    sheet_name = _select_sheet(names, sheet)
    worksheet = book.sheet_by_name(sheet_name)
    return _rows_to_frame(_xls_sheet_rows(worksheet)), sheet_name


def _xls_sheet_rows(worksheet: object) -> list[list[str]]:
    import xlrd

    datemode = worksheet.book.datemode
    rows: list[list[str]] = []
    for row_index in range(worksheet.nrows):
        rendered: list[str] = []
        for column_index in range(worksheet.ncols):
            cell = worksheet.cell(row_index, column_index)
            if cell.ctype == xlrd.XL_CELL_DATE:
                rendered.append(_excel_text(xlrd.xldate_as_datetime(cell.value, datemode)))
            elif cell.ctype in {xlrd.XL_CELL_EMPTY, xlrd.XL_CELL_BLANK}:
                rendered.append("")
            else:
                rendered.append(_excel_text(cell.value))
        rows.append(rendered)
    return rows


def _xls_sheet_names(data: bytes) -> tuple[str, ...]:
    book = _open_xls(data)
    names = tuple(book.sheet_names())
    if not names:
        raise FileLoadError("The Excel workbook has no worksheets.", code="empty_file")
    return names


def _open_xls(data: bytes) -> object:
    _require_xlrd()
    import xlrd

    try:
        return xlrd.open_workbook(file_contents=data)
    except xlrd.XLRDError as exc:
        raise _invalid_workbook(exc) from exc


def _require_openpyxl() -> None:
    if importlib.util.find_spec("openpyxl") is None:
        raise FileLoadError(
            "Excel .xlsx files need the openpyxl package, which is not installed.",
            code="xlsx_reader_unavailable",
        )


def _require_xlrd() -> None:
    if importlib.util.find_spec(XLS_READER) is None:
        raise FileLoadError(
            (
                "Excel .xls reading needs xlrd 2.0.1 or newer. "
                "This environment does not have xlrd. "
                "Save the file as .xlsx or .csv and upload that instead."
            ),
            code="xls_reader_unavailable",
        )
    import xlrd

    version = _version_tuple(getattr(xlrd, "__VERSION__", "0"))
    if version < XLS_MINIMUM:
        found = getattr(xlrd, "__VERSION__", "unknown")
        raise FileLoadError(
            (
                f"Excel .xls reading needs xlrd 2.0.1 or newer. "
                f"The installed xlrd version is {found}."
            ),
            code="xls_reader_incompatible",
        )


def _version_tuple(version: str) -> tuple[int, ...]:
    parts: list[int] = []
    for piece in version.split("."):
        if not piece.isdigit():
            break
        parts.append(int(piece))
    return tuple(parts)


def _select_sheet(names: list[str], sheet: str | int | None) -> str:
    if sheet is None:
        return names[0]
    if isinstance(sheet, bool) or not isinstance(sheet, (str, int)):
        raise FileLoadError(
            "A worksheet must be selected by name or zero-based index.",
            code="invalid_worksheet",
        )
    if isinstance(sheet, int):
        if sheet < 0 or sheet >= len(names):
            available = ", ".join(names)
            raise FileLoadError(
                (
                    f"Worksheet index {sheet} is outside 0..{len(names) - 1}. "
                    f"Available worksheets: {available}."
                ),
                code="missing_worksheet",
            )
        return names[sheet]
    if sheet not in names:
        available = ", ".join(names)
        raise FileLoadError(
            f"Worksheet '{sheet}' was not found. Available worksheets: {available}.",
            code="missing_worksheet",
        )
    return sheet


def _rows_to_frame(rows: list[list[str]]) -> pd.DataFrame:
    width = 0
    for row in rows:
        for index, value in enumerate(row, start=1):
            if value != "":
                width = max(width, index)
    if width == 0:
        raise FileLoadError("The worksheet is empty.", code="empty_file")
    clipped = [row[:width] for row in rows]
    header = clipped[0]
    _require_usable_header(header)
    records: list[list[str]] = []
    for row in clipped[1:]:
        records.append(row + [""] * (width - len(row)))
    return _frame(records, header)


def _require_usable_header(header: list[str]) -> None:
    if any(not name.strip() for name in header):
        raise FileLoadError(
            "The file has a blank column name. Name every column before loading.",
            code="blank_column_name",
        )
    duplicates = [name for name, count in Counter(header).items() if count > 1]
    if duplicates:
        quoted = ", ".join(repr(name) for name in duplicates)
        raise FileLoadError(
            (
                f"The file has duplicate column names: {quoted}. "
                "Rename the duplicates so each column is unambiguous."
            ),
            code="duplicate_columns",
        )


def _frame(records: list[list[str]], header: list[str]) -> pd.DataFrame:
    frame = pd.DataFrame(records, columns=header)
    return frame.astype("string")


def _excel_text(value: object) -> str:
    """Render one Excel cell as text without adding leading zeros."""
    if value is None or value == "":
        return ""
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return ""
        if value.is_integer():
            return str(int(value))
        return format(value, ".15f").rstrip("0").rstrip(".")
    if isinstance(value, datetime):
        if value.hour == value.minute == value.second == value.microsecond == 0:
            return value.strftime("%Y-%m-%d")
        return value.strftime("%Y-%m-%d %H:%M:%S")
    if isinstance(value, date):
        return value.strftime("%Y-%m-%d")
    return str(value)


def _invalid_workbook(exc: Exception) -> FileLoadError:
    detail = str(exc).strip()
    message = "The Excel workbook could not be read. The file is not a valid workbook."
    if detail:
        message = f"{message} ({detail})"
    return FileLoadError(message, code="invalid_workbook")
