"""Load the raw Superstore CSV into SQLite.

Source fields are stored as text, including dates and postal codes. The loader
does not clean or transform values. A rerun replaces ``raw_superstore`` inside
one transaction so rows are not appended.
"""

from __future__ import annotations

import csv
import logging
import sys
from dataclasses import dataclass
from pathlib import Path

from sqlalchemy import Column, MetaData, Table, Text, create_engine, insert, text
from sqlalchemy.engine import Engine

from src.config import Settings, configure_logging

LOGGER = logging.getLogger("superstore.data")
SOURCE_FILENAME = "superstore.csv"
SOURCE_ENCODING = "latin1"
TABLE_NAME = "raw_superstore"
REPORT_NAME = "database_validation.md"
EXPECTED_ROWS = 9_994
EXPECTED_COLUMNS = 21
TEXT_COLUMNS = ("Order Date", "Ship Date", "Postal Code")


@dataclass(frozen=True)
class Check:
    """One CSV-to-database validation result."""

    name: str
    passed: bool
    detail: str


def read_source_csv(path: Path) -> tuple[list[str], list[tuple[str, ...]]]:
    """Read the CSV as text so values stay as they appear in the file.

    Args:
        path: Source CSV. The file is opened read-only.

    Returns:
        Header names and data rows.

    Raises:
        FileNotFoundError: ``path`` is not a file.
        ValueError: The file is empty, has duplicate headers, or a short row.
    """
    if not path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {path}")
    try:
        with path.open(encoding=SOURCE_ENCODING, newline="") as handle:
            reader = csv.reader(handle)
            try:
                header = next(reader)
            except StopIteration as exc:
                raise ValueError(f"Dataset file is empty: {path}") from exc
            rows = [tuple(row) for row in reader]
    except UnicodeError as exc:
        raise ValueError(f"Could not read dataset {path}: {exc}") from exc

    if len(header) != len(set(header)):
        raise ValueError("CSV header contains duplicate column names.")
    for row_number, row in enumerate(rows, start=2):
        if len(row) != len(header):
            raise ValueError(
                f"Row {row_number} has {len(row)} fields; header has {len(header)}."
            )
    return header, rows


def build_table(columns: list[str]) -> Table:
    """Build the raw table with every source column stored as text."""
    metadata = MetaData()
    return Table(
        TABLE_NAME,
        metadata,
        *[Column(name, Text(), quote=True) for name in columns],
    )


def replace_raw_table(
    engine: Engine,
    table: Table,
    columns: list[str],
    rows: list[tuple[str, ...]],
) -> None:
    """Drop and reload ``raw_superstore`` in a single transaction.

    A failed load rolls back the replacement, so an existing table is not
    left empty and a successful load does not append to old rows.
    """
    records = [dict(zip(columns, row, strict=True)) for row in rows]
    with engine.begin() as connection:
        connection.execute(text(f'DROP TABLE IF EXISTS "{TABLE_NAME}"'))
        table.create(connection)
        if records:
            connection.execute(insert(table), records)


def read_database(
    engine: Engine,
    columns: list[str],
) -> tuple[list[tuple[str, str]], list[tuple[str, ...]]]:
    """Return SQLite column types and rows in load order.

    Raises:
        ValueError: The raw table does not exist.
    """
    quoted = ", ".join(_quote(column) for column in columns)
    with engine.connect() as connection:
        schema = connection.execute(text(f'PRAGMA table_info("{TABLE_NAME}")')).all()
        if not schema:
            raise ValueError(f"Table {TABLE_NAME} was not created.")
        result = connection.execute(
            text(f"SELECT {quoted} FROM {TABLE_NAME} ORDER BY rowid")
        )
        stored = [tuple("" if value is None else str(value) for value in row) for row in result]
    column_types = [(str(row[1]), str(row[2]).upper()) for row in schema]
    return column_types, stored


def validate_load(
    columns: list[str],
    source_rows: list[tuple[str, ...]],
    column_types: list[tuple[str, str]],
    stored_rows: list[tuple[str, ...]],
) -> list[Check]:
    """Compare the CSV with the loaded table."""
    database_columns = [name for name, _type in column_types]
    type_by_column = dict(column_types)
    mismatches = [
        index
        for index, (source, stored) in enumerate(
            zip(source_rows, stored_rows, strict=False),
            start=1,
        )
        if source != stored
    ]
    required_text = [
        column
        for column in TEXT_COLUMNS
        if type_by_column.get(column) != "TEXT"
    ]
    non_text = [name for name, column_type in column_types if column_type != "TEXT"]
    return [
        Check(
            "Row count",
            len(source_rows) == len(stored_rows) == EXPECTED_ROWS,
            f"CSV rows={len(source_rows):,}; database rows={len(stored_rows):,}; "
            f"expected={EXPECTED_ROWS:,}.",
        ),
        Check(
            "Column names",
            columns == database_columns and len(columns) == EXPECTED_COLUMNS,
            f"CSV and database columns match in name and order: {columns == database_columns}. "
            f"Count={len(database_columns)}; expected={EXPECTED_COLUMNS}.",
        ),
        Check(
            "Schema",
            not required_text and not non_text and len(column_types) == len(columns),
            "Order Date, Ship Date, and Postal Code are TEXT. "
            f"Non-TEXT columns: {non_text or 'none'}.",
        ),
        Check(
            "Source values",
            len(source_rows) == len(stored_rows) and not mismatches,
            _value_detail(len(source_rows), len(stored_rows), mismatches),
        ),
    ]


def render_validation_report(
    source: Path,
    database: Path,
    columns: list[str],
    column_types: list[tuple[str, str]],
    checks: list[Check],
) -> str:
    """Render the validation report."""
    lines = [
        "# Superstore database validation",
        "",
        f"- Source: `{source.as_posix()}`",
        f"- Encoding: `{SOURCE_ENCODING}`",
        f"- Database: `{database.as_posix()}`",
        f"- Table: `{TABLE_NAME}`",
        "- The CSV was read only. Values were stored as text without cleaning.",
        "- A rerun replaces this table in one transaction instead of appending.",
        "",
        "## Checks",
        "",
        "| Check | Result | Detail |",
        "| --- | --- | --- |",
    ]
    for check in checks:
        result = "pass" if check.passed else "fail"
        lines.append(f"| {check.name} | {result} | {_md(check.detail)} |")
    lines.extend(
        [
            "",
            "## Schema",
            "",
            "| Column | SQLite type |",
            "| --- | --- |",
        ]
    )
    for name, column_type in column_types:
        lines.append(f"| {_md(name)} | {column_type} |")
    if [name for name, _type in column_types] != columns:
        lines.extend(["", "Database column order differs from the CSV header.", ""])
    lines.append("")
    return "\n".join(lines)


def write_report(path: Path, report: str) -> None:
    """Write the validation report. Profiling reports are not touched."""
    if path.name != REPORT_NAME:
        raise ValueError(f"Refusing to write an unexpected report file: {path}")
    if not path.parent.is_dir():
        raise OSError(f"Reports directory does not exist: {path.parent}")
    path.write_text(report, encoding="utf-8")


def load_raw_superstore(source: Path, database: Path, report_path: Path) -> list[Check]:
    """Replace the raw table, validate it against the CSV, and write the report.

    The source size and modification time must be unchanged when this returns.
    """
    before = source.stat()
    columns, rows = read_source_csv(source)
    engine = create_engine(_sqlite_url(database))
    try:
        replace_raw_table(engine, build_table(columns), columns, rows)
        column_types, stored_rows = read_database(engine, columns)
    finally:
        engine.dispose()
    checks = validate_load(columns, rows, column_types, stored_rows)
    write_report(
        report_path,
        render_validation_report(source, database, columns, column_types, checks),
    )
    after = source.stat()
    if after.st_size != before.st_size or after.st_mtime_ns != before.st_mtime_ns:
        raise RuntimeError(f"Source dataset was modified during load: {source}")
    return checks


def main() -> int:
    """Load ``data/raw/superstore.csv`` into ``data/superstore.db``."""
    try:
        settings = Settings.from_env()
        settings.validate()
        configure_logging(settings.log_level)
        source = settings.raw_data_dir / SOURCE_FILENAME
        checks = load_raw_superstore(
            source,
            settings.database_path,
            settings.reports_dir / REPORT_NAME,
        )
    except (OSError, ValueError, RuntimeError) as exc:
        LOGGER.error("%s", exc)
        print(f"Database load failed: {exc}", file=sys.stderr)
        return 1

    print(f"Database: {settings.database_path}")
    print(f"Report: {settings.reports_dir / REPORT_NAME}")
    for check in checks:
        status = "pass" if check.passed else "fail"
        print(f"- [{status}] {check.name}: {check.detail}")
    return 0 if all(check.passed for check in checks) else 1


def _sqlite_url(database: Path) -> str:
    return "sqlite:///" + database.resolve().as_posix()


def _quote(identifier: str) -> str:
    return '"' + identifier.replace('"', '""') + '"'


def _value_detail(source_count: int, stored_count: int, mismatches: list[int]) -> str:
    if source_count != stored_count:
        return (
            f"Row counts differ, so field comparison stopped at the shorter file. "
            f"CSV={source_count:,}; database={stored_count:,}."
        )
    if not mismatches:
        return f"All {source_count:,} rows match the CSV text in load order."
    sample = ", ".join(str(number) for number in mismatches[:5])
    return f"{len(mismatches):,} rows differ from the CSV. First row numbers: {sample}."


def _md(value: object) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


if __name__ == "__main__":
    sys.exit(main())
