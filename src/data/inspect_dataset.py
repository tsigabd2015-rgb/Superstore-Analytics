"""Profile the raw Superstore CSV and write Markdown reports.

The source file is opened read-only. Dates are parsed only in memory so
shipping duration can be described. This module does not clean, delete,
rename, or impute records.
"""

from __future__ import annotations

import logging
import sys
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src.config import Settings, configure_logging

LOGGER = logging.getLogger("superstore.data")
SOURCE_FILENAME = "superstore.csv"
SOURCE_ENCODING = "latin1"
EXPECTED_ROWS = 9_994
EXPECTED_COLUMNS = 21
DATE_COLUMNS = ("Order Date", "Ship Date")
MEASURE_COLUMNS = ("Sales", "Profit", "Quantity", "Discount")
DATE_FORMAT = "%m/%d/%Y"
PROFILE_NAME = "dataset_profile.md"
DICTIONARY_NAME = "data_dictionary.md"

COLUMN_GUIDE: dict[str, tuple[str, str]] = {
    "Row ID": (
        "Surrogate identifier for one order line.",
        "Check that each extracted row is unique. Do not use it as a business key.",
    ),
    "Order ID": (
        "Identifier of a customer order. One order usually contains several lines.",
        "Aggregate to order level. Do not treat one row as one order.",
    ),
    "Order Date": (
        "Calendar date the order was placed, stored as month/day/year text.",
        "Sales trends, seasonality, and forecasting.",
    ),
    "Ship Date": (
        "Calendar date the order shipped, stored as month/day/year text.",
        "Fulfillment speed and shipping-duration analysis.",
    ),
    "Ship Mode": (
        "Service level used to ship the order.",
        "Compare speed and profitability across shipping methods.",
    ),
    "Customer ID": (
        "Stable identifier of the customer who placed the order.",
        "Repeat-purchase, RFM, and customer-segmentation analysis.",
    ),
    "Customer Name": (
        "Display name of the customer.",
        "Readable report labels. Prefer Customer ID for matching.",
    ),
    "Segment": (
        "Customer market segment, such as Consumer, Corporate, or Home Office.",
        "Segment sales and profitability.",
    ),
    "Country": (
        "Country where the order was delivered.",
        "Confirm geographic coverage before country-level analysis.",
    ),
    "City": (
        "Delivery city.",
        "City-level demand and performance.",
    ),
    "State": (
        "Delivery state.",
        "State rankings and regional drill-down.",
    ),
    "Postal Code": (
        "United States ZIP code stored as an integer.",
        "Geographic grouping. Integers can drop a leading zero.",
    ),
    "Region": (
        "Sales region: Central, East, South, or West.",
        "Regional dashboards and comparisons.",
    ),
    "Product ID": (
        "Identifier of the product on the order line.",
        "Product performance and assortment analysis.",
    ),
    "Category": (
        "Top-level merchandise category.",
        "Category mix, sales, and margin.",
    ),
    "Sub-Category": (
        "Merchandise category below Category.",
        "Finer product-mix and margin analysis.",
    ),
    "Product Name": (
        "Description of the product sold on the line.",
        "Assortment review and product labeling.",
    ),
    "Sales": (
        "Revenue amount for the order line.",
        "Sales KPIs, trends, and contribution.",
    ),
    "Quantity": (
        "Number of units on the order line.",
        "Volume, average selling quantity, and outliers.",
    ),
    "Discount": (
        "Discount rate for the line, stored as a fraction of list price.",
        "Discount depth and its relationship with profit.",
    ),
    "Profit": (
        "Profit amount for the order line. Negative values are losses.",
        "Profitability, loss-making lines, and margin.",
    ),
}


@dataclass(frozen=True)
class QualityIssue:
    """One potential data-quality finding."""

    severity: str
    check: str
    detail: str


def load_raw_dataset(path: Path) -> pd.DataFrame:
    """Load the Superstore CSV without changing it.

    Args:
        path: Path to the source CSV.

    Returns:
        The dataset as read from disk.

    Raises:
        FileNotFoundError: ``path`` is not a file.
        ValueError: The file cannot be parsed with the required encoding.
    """
    if not path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {path}")
    try:
        frame = pd.read_csv(path, encoding=SOURCE_ENCODING)
    except (OSError, UnicodeError, pd.errors.ParserError) as exc:
        raise ValueError(f"Could not read dataset {path}: {exc}") from exc
    if frame.empty:
        raise ValueError(f"Dataset contains no rows: {path}")
    return frame


def parse_dates(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with order and ship dates parsed in memory.

    Args:
        frame: Raw dataset. It is not modified.

    Returns:
        A copy whose date columns are datetimes. Unparseable values become
        missing timestamps.
    """
    parsed = frame.copy()
    for column in DATE_COLUMNS:
        if column not in parsed.columns:
            continue
        parsed[column] = pd.to_datetime(
            parsed[column],
            format=DATE_FORMAT,
            errors="coerce",
        )
    return parsed


def _column_present(frame: pd.DataFrame, column: str) -> bool:
    return column in frame.columns


def profile_missing(frame: pd.DataFrame) -> pd.DataFrame:
    """Count missing values and their share of rows for every column."""
    missing = frame.isna().sum()
    summary = pd.DataFrame(
        {
            "column": missing.index.astype(str),
            "missing": missing.to_numpy(),
            "percent": (missing / len(frame) * 100).to_numpy(),
        }
    )
    return summary.sort_values(["missing", "column"], ascending=[False, True])


def profile_measures(frame: pd.DataFrame) -> pd.DataFrame:
    """Describe the numeric business measures that are present."""
    rows: list[dict[str, object]] = []
    for column in MEASURE_COLUMNS:
        if column not in frame.columns:
            continue
        series = pd.to_numeric(frame[column], errors="coerce")
        rows.append(
            {
                "measure": column,
                "count": int(series.notna().sum()),
                "sum": float(series.sum(skipna=True)),
                "mean": float(series.mean()),
                "std": float(series.std()),
                "min": float(series.min()),
                "p25": float(series.quantile(0.25)),
                "median": float(series.median()),
                "p75": float(series.quantile(0.75)),
                "max": float(series.max()),
                "negative": int((series < 0).sum()),
                "zero": int((series == 0).sum()),
            }
        )
    return pd.DataFrame(rows)


def value_counts(frame: pd.DataFrame, column: str) -> pd.DataFrame:
    """Return category frequencies with row share, sales, and profit."""
    if column not in frame.columns:
        return pd.DataFrame()
    grouped = (
        frame.groupby(column, dropna=False)
        .agg(
            rows=("Row ID", "size") if "Row ID" in frame.columns else (column, "size"),
            sales=("Sales", "sum") if "Sales" in frame.columns else (column, "size"),
            profit=("Profit", "sum") if "Profit" in frame.columns else (column, "size"),
        )
        .reset_index()
    )
    grouped["row_percent"] = grouped["rows"] / len(frame) * 100
    return grouped.sort_values(["rows", column], ascending=[False, True])


def shipping_duration(parsed: pd.DataFrame) -> pd.Series:
    """Return ship date minus order date, in days."""
    if any(column not in parsed.columns for column in DATE_COLUMNS):
        return pd.Series(dtype="float64")
    return (parsed["Ship Date"] - parsed["Order Date"]).dt.days


def collect_quality_issues(
    raw: pd.DataFrame,
    parsed: pd.DataFrame,
) -> list[QualityIssue]:
    """Collect defects and conditions that need review. Records are not changed."""
    issues: list[QualityIssue] = []
    row_count, column_count = raw.shape
    if row_count != EXPECTED_ROWS or column_count != EXPECTED_COLUMNS:
        issues.append(
            QualityIssue(
                "warning",
                "Dimensions",
                f"Expected {EXPECTED_ROWS:,} rows and {EXPECTED_COLUMNS} columns; "
                f"found {row_count:,} rows and {column_count} columns.",
            )
        )

    missing = raw.isna().sum()
    missing = missing[missing > 0]
    if missing.empty:
        issues.append(
            QualityIssue("note", "Missing values", "No missing values in any column.")
        )
    else:
        details = ", ".join(f"{name}={int(count):,}" for name, count in missing.items())
        issues.append(QualityIssue("warning", "Missing values", details))

    duplicate_rows = int(raw.duplicated().sum())
    if duplicate_rows:
        issues.append(
            QualityIssue(
                "warning",
                "Duplicate rows",
                f"{duplicate_rows:,} fully duplicate rows.",
            )
        )

    if _column_present(raw, "Row ID"):
        duplicate_ids = int(raw["Row ID"].duplicated().sum())
        if duplicate_ids:
            issues.append(
                QualityIssue(
                    "warning",
                    "Row ID",
                    f"{duplicate_ids:,} duplicate Row ID values.",
                )
            )
        expected_ids = set(range(1, row_count + 1))
        actual_ids = set(raw["Row ID"].tolist())
        if actual_ids != expected_ids:
            issues.append(
                QualityIssue(
                    "warning",
                    "Row ID sequence",
                    "Row ID is not exactly the integers 1 through the row count.",
                )
            )

    if _column_present(parsed, "Order Date"):
        invalid_dates = int(parsed["Order Date"].isna().sum())
        if invalid_dates:
            issues.append(
                QualityIssue(
                    "warning",
                    "Order Date",
                    f"{invalid_dates:,} values do not match {DATE_FORMAT}.",
                )
            )
    if _column_present(parsed, "Ship Date"):
        invalid_dates = int(parsed["Ship Date"].isna().sum())
        if invalid_dates:
            issues.append(
                QualityIssue(
                    "warning",
                    "Ship Date",
                    f"{invalid_dates:,} values do not match {DATE_FORMAT}.",
                )
            )

    duration = shipping_duration(parsed)
    if not duration.empty:
        negative_duration = int((duration < 0).sum())
        if negative_duration:
            issues.append(
                QualityIssue(
                    "warning",
                    "Shipping duration",
                    f"{negative_duration:,} lines have a ship date before the order date.",
                )
            )

    if _column_present(raw, "Order ID"):
        inconsistent = _inconsistent_order_attributes(raw)
        if inconsistent:
            issues.append(
                QualityIssue(
                    "warning",
                    "Order attributes",
                    "Some Order IDs have conflicting "
                    + ", ".join(f"{column} ({count:,})" for column, count in inconsistent)
                    + ".",
                )
            )

    _numeric_quality(raw, issues)
    _text_quality(raw, issues)
    _identifier_quality(raw, issues)
    return issues


def _inconsistent_order_attributes(raw: pd.DataFrame) -> list[tuple[str, int]]:
    findings: list[tuple[str, int]] = []
    for column in ("Order Date", "Ship Date", "Ship Mode", "Customer ID", "Region"):
        if column not in raw.columns:
            continue
        counts = raw.groupby("Order ID")[column].nunique(dropna=False)
        conflicts = int((counts > 1).sum())
        if conflicts:
            findings.append((column, conflicts))
    return findings


def _numeric_quality(raw: pd.DataFrame, issues: list[QualityIssue]) -> None:
    if _column_present(raw, "Sales"):
        negative_sales = int((raw["Sales"] < 0).sum())
        if negative_sales:
            issues.append(
                QualityIssue(
                    "warning",
                    "Negative sales",
                    f"{negative_sales:,} lines have Sales below zero.",
                )
            )
    if _column_present(raw, "Profit"):
        negative_profit = int((raw["Profit"] < 0).sum())
        if negative_profit:
            issues.append(
                QualityIssue(
                    "review",
                    "Negative profit",
                    f"{negative_profit:,} lines have Profit below zero. "
                    "These are losses, not automatically invalid rows.",
                )
            )
    if _column_present(raw, "Quantity"):
        invalid_quantity = int((raw["Quantity"] <= 0).sum())
        if invalid_quantity:
            issues.append(
                QualityIssue(
                    "warning",
                    "Quantity",
                    f"{invalid_quantity:,} lines have Quantity of zero or less.",
                )
            )
    if _column_present(raw, "Discount"):
        invalid_discount = int(((raw["Discount"] < 0) | (raw["Discount"] > 1)).sum())
        if invalid_discount:
            issues.append(
                QualityIssue(
                    "warning",
                    "Discount",
                    f"{invalid_discount:,} lines have Discount outside 0 to 1.",
                )
            )
    if _column_present(raw, "Postal Code"):
        short_codes = int((raw["Postal Code"] < 10_000).sum())
        if short_codes:
            issues.append(
                QualityIssue(
                    "warning",
                    "Postal Code",
                    f"{short_codes:,} ZIP codes have fewer than five digits. "
                    "A leading zero may have been lost because the field is an integer.",
                )
            )


def _text_quality(raw: pd.DataFrame, issues: list[QualityIssue]) -> None:
    text_columns = raw.select_dtypes(include=["object", "string"]).columns
    padded: list[str] = []
    for column in text_columns:
        series = raw[column]
        has_padding = series.dropna().map(lambda value: value != value.strip()).any()
        if bool(has_padding):
            padded.append(str(column))
    if padded:
        issues.append(
            QualityIssue(
                "warning",
                "Whitespace",
                "Leading or trailing spaces in: " + ", ".join(padded) + ".",
            )
        )


def _identifier_quality(raw: pd.DataFrame, issues: list[QualityIssue]) -> None:
    _conflicting_labels(raw, "Customer ID", "Customer Name", "Customer ID", issues)
    _conflicting_labels(raw, "Product ID", "Product Name", "Product ID", issues)


def _conflicting_labels(
    raw: pd.DataFrame,
    key: str,
    label: str,
    check: str,
    issues: list[QualityIssue],
) -> None:
    if key not in raw.columns or label not in raw.columns:
        return
    counts = raw.groupby(key)[label].nunique(dropna=False)
    conflicts = int((counts > 1).sum())
    if conflicts:
        issues.append(
            QualityIssue(
                "warning",
                check,
                f"{conflicts:,} {key} values map to more than one {label}.",
            )
        )


def render_dataset_profile(
    raw: pd.DataFrame,
    parsed: pd.DataFrame,
    source: Path,
    issues: list[QualityIssue],
) -> str:
    """Render the dataset profile as Markdown."""
    sections = [
        _header(source, raw),
        _dimensions_section(raw),
        _dtype_section(raw),
        _missing_section(raw),
        _duplicate_section(raw),
        _identifier_section(raw),
        _date_section(parsed),
        _shipping_section(parsed),
        _measure_section(raw),
        _group_section(raw, "Category"),
        _group_section(raw, "Sub-Category"),
        _group_section(raw, "Segment"),
        _group_section(raw, "Region"),
        _negative_section(raw),
        _quality_section(issues),
    ]
    return "\n".join(section for section in sections if section)


def render_data_dictionary(raw: pd.DataFrame) -> str:
    """Render a dictionary entry for every column in the file."""
    lines = [
        "# Superstore data dictionary",
        "",
        "Each row is one order line from the Kaggle Sample Superstore file.",
        "The original CSV is unchanged. Types are the types Pandas assigned on load.",
        "",
        "| Column | Type | Business meaning | Example | Analytical use |",
        "| --- | --- | --- | --- | --- |",
    ]
    for column in raw.columns:
        meaning, use = COLUMN_GUIDE.get(
            str(column),
            ("No business definition is recorded for this column.", "Review before use."),
        )
        example = _example_value(raw[column])
        lines.append(
            "| {name} | {dtype} | {meaning} | {example} | {use} |".format(
                name=_md(column),
                dtype=_md(str(raw[column].dtype)),
                meaning=_md(meaning),
                example=_md(example),
                use=_md(use),
            )
        )
    lines.append("")
    undocumented = [str(column) for column in raw.columns if str(column) not in COLUMN_GUIDE]
    if undocumented:
        lines.extend(
            [
                "## Undocumented columns",
                "",
                "These columns were present but have no curated definition: "
                + ", ".join(undocumented)
                + ".",
                "",
            ]
        )
    return "\n".join(lines)


def write_reports(
    profile: str,
    dictionary: str,
    reports_dir: Path,
) -> tuple[Path, Path]:
    """Write both Markdown reports under ``reports_dir``.

    Raises:
        OSError: A report cannot be written.
    """
    if not reports_dir.is_dir():
        raise OSError(f"Reports directory does not exist: {reports_dir}")
    profile_path = reports_dir / PROFILE_NAME
    dictionary_path = reports_dir / DICTIONARY_NAME
    profile_path.write_text(profile, encoding="utf-8")
    dictionary_path.write_text(dictionary, encoding="utf-8")
    return profile_path, dictionary_path


def profile_dataset(source: Path, reports_dir: Path) -> tuple[Path, Path, list[QualityIssue]]:
    """Load the source CSV, write reports, and confirm the CSV is unchanged.

    Returns:
        Profile path, dictionary path, and the quality findings.
    """
    before = source.stat()
    raw = load_raw_dataset(source)
    parsed = parse_dates(raw)
    issues = collect_quality_issues(raw, parsed)
    profile_path, dictionary_path = write_reports(
        render_dataset_profile(raw, parsed, source, issues),
        render_data_dictionary(raw),
        reports_dir,
    )
    after = source.stat()
    if after.st_size != before.st_size or after.st_mtime_ns != before.st_mtime_ns:
        raise RuntimeError(f"Source dataset was modified during profiling: {source}")
    return profile_path, dictionary_path, issues


def main() -> int:
    """Profile ``data/raw/superstore.csv`` and write the two reports."""
    try:
        settings = Settings.from_env()
        settings.validate()
        configure_logging(settings.log_level)
        source = settings.raw_data_dir / SOURCE_FILENAME
        profile_path, dictionary_path, issues = profile_dataset(
            source,
            settings.reports_dir,
        )
    except (OSError, ValueError, RuntimeError) as exc:
        LOGGER.error("%s", exc)
        print(f"Profiling failed: {exc}", file=sys.stderr)
        return 1

    warnings = [issue for issue in issues if issue.severity == "warning"]
    reviews = [issue for issue in issues if issue.severity == "review"]
    print(f"Profile: {profile_path}")
    print(f"Dictionary: {dictionary_path}")
    print(f"Warnings: {len(warnings)}")
    print(f"Review items: {len(reviews)}")
    for issue in warnings + reviews:
        print(f"- [{issue.severity}] {issue.check}: {issue.detail}")
    return 0


def _header(source: Path, raw: pd.DataFrame) -> str:
    return "\n".join(
        [
            "# Superstore dataset profile",
            "",
            f"- Source: `{source.as_posix()}`",
            f"- Encoding: `{SOURCE_ENCODING}`",
            f"- Rows: {raw.shape[0]:,}",
            f"- Columns: {raw.shape[1]}",
            "- Grain: one row is one order line.",
            "- The source CSV was read only and was not cleaned or imputed.",
            "",
        ]
    )


def _dimensions_section(raw: pd.DataFrame) -> str:
    match = raw.shape == (EXPECTED_ROWS, EXPECTED_COLUMNS)
    status = "matches" if match else "does not match"
    return "\n".join(
        [
            "## Dimensions",
            "",
            f"The file has {raw.shape[0]:,} rows and {raw.shape[1]} columns. "
            f"This {status} the expected Sample Superstore size of "
            f"{EXPECTED_ROWS:,} rows and {EXPECTED_COLUMNS} columns.",
            "",
        ]
    )


def _dtype_section(raw: pd.DataFrame) -> str:
    rows = [
        (_md(column), _md(str(dtype)))
        for column, dtype in raw.dtypes.items()
    ]
    return _section("Columns and data types", ["Column", "Stored type"], rows)


def _missing_section(raw: pd.DataFrame) -> str:
    summary = profile_missing(raw)
    rows = [
        (_md(record.column), f"{int(record.missing):,}", f"{record.percent:.2f}%")
        for record in summary.itertuples(index=False)
    ]
    return _section("Missing values", ["Column", "Missing", "Percent"], rows)


def _duplicate_section(raw: pd.DataFrame) -> str:
    return "\n".join(
        [
            "## Duplicate rows",
            "",
            f"Complete duplicate rows: {int(raw.duplicated().sum()):,}.",
            "",
        ]
    )


def _identifier_section(raw: pd.DataFrame) -> str:
    lines = ["## Identifiers", ""]
    if _column_present(raw, "Row ID"):
        unique = int(raw["Row ID"].nunique())
        lines.append(
            f"Row ID has {unique:,} distinct values across {len(raw):,} rows. "
            f"Duplicate Row ID values: {int(raw['Row ID'].duplicated().sum()):,}."
        )
    if _column_present(raw, "Order ID"):
        orders = int(raw["Order ID"].nunique())
        sizes = raw.groupby("Order ID").size()
        lines.append(
            f"Order ID has {orders:,} distinct values. "
            "An order is not unique per row. "
            f"Lines per order range from {int(sizes.min())} to {int(sizes.max())}, "
            f"with a mean of {sizes.mean():.2f}."
        )
    lines.append("")
    return "\n".join(lines)


def _date_section(parsed: pd.DataFrame) -> str:
    lines = ["## Order and ship dates", ""]
    for column in DATE_COLUMNS:
        if column not in parsed.columns:
            lines.append(f"{column} is not present.")
            continue
        valid = parsed[column].dropna()
        if valid.empty:
            lines.append(f"{column}: no values matched `{DATE_FORMAT}`.")
            continue
        lines.append(
            f"{column}: {valid.min():%Y-%m-%d} through {valid.max():%Y-%m-%d} "
            f"({int(parsed[column].isna().sum()):,} unparseable)."
        )
    lines.append("")
    return "\n".join(lines)


def _shipping_section(parsed: pd.DataFrame) -> str:
    duration = shipping_duration(parsed).dropna()
    lines = [
        "## Shipping duration",
        "",
        "Duration is ship date minus order date, calculated in memory for this profile.",
        "",
    ]
    if duration.empty:
        lines.append("Shipping duration could not be calculated.")
        lines.append("")
        return "\n".join(lines)
    lines.append(
        f"Calculated for {len(duration):,} lines. "
        f"Minimum {int(duration.min())} days, median {duration.median():.1f} days, "
        f"mean {duration.mean():.2f} days, maximum {int(duration.max())} days. "
        f"Negative durations: {int((duration < 0).sum()):,}."
    )
    lines.extend(["", "| Days | Lines |", "| --- | ---: |"])
    counts = duration.astype(int).value_counts().sort_index()
    for days, count in counts.items():
        lines.append(f"| {int(days)} | {int(count):,} |")
    lines.append("")
    return "\n".join(lines)


def _measure_section(raw: pd.DataFrame) -> str:
    summary = profile_measures(raw)
    if summary.empty:
        return "## Numeric summaries\n\nNone of the expected measure columns are present.\n"
    headers = [
        "Measure",
        "Count",
        "Sum",
        "Mean",
        "Std",
        "Min",
        "P25",
        "Median",
        "P75",
        "Max",
        "Negative",
        "Zero",
    ]
    rows = []
    for record in summary.itertuples(index=False):
        digits = 4 if record.measure == "Discount" else 2
        rows.append(
            (
                record.measure,
                f"{record.count:,}",
                _num(record.sum, digits),
                _num(record.mean, digits),
                _num(record.std, digits),
                _num(record.min, digits),
                _num(record.p25, digits),
                _num(record.median, digits),
                _num(record.p75, digits),
                _num(record.max, digits),
                f"{record.negative:,}",
                f"{record.zero:,}",
            )
        )
    return _section("Sales, profit, quantity, and discount", headers, rows)


def _group_section(raw: pd.DataFrame, column: str) -> str:
    summary = value_counts(raw, column)
    if summary.empty:
        return f"## {column}\n\nColumn is not present.\n"
    rows = [
        (
            _md(label),
            f"{int(row_count):,}",
            f"{row_percent:.2f}%",
            _num(float(sales), 2),
            _num(float(profit), 2),
        )
        for label, row_count, sales, profit, row_percent in summary.itertuples(
            index=False,
            name=None,
        )
    ]
    return _section(
        column,
        [column, "Rows", "Row share", "Sales", "Profit"],
        rows,
    )


def _negative_section(raw: pd.DataFrame) -> str:
    lines = ["## Negative sales and negative profit", ""]
    if _column_present(raw, "Sales"):
        sales = raw.loc[raw["Sales"] < 0, ["Row ID", "Order ID", "Sales", "Profit"]]
        lines.append(f"Negative sales records: {len(sales):,}.")
        if not sales.empty:
            lines.extend(["", _frame_table(sales.head(20)), ""])
    if _column_present(raw, "Profit"):
        losses = raw["Profit"] < 0
        lines.append(
            f"Negative profit records: {int(losses.sum()):,}. "
            f"Their combined profit is {_num(float(raw.loc[losses, 'Profit'].sum()), 2)}."
        )
    lines.append("")
    return "\n".join(lines)


def _quality_section(issues: list[QualityIssue]) -> str:
    rows = [
        (issue.severity, _md(issue.check), _md(issue.detail))
        for issue in issues
    ]
    if not rows:
        return "## Potential data-quality issues\n\nNo issues were flagged.\n"
    return _section(
        "Potential data-quality issues",
        ["Severity", "Check", "Detail"],
        rows,
    )


def _section(
    title: str,
    headers: list[str],
    rows: list[tuple[object, ...]],
) -> str:
    table = [
        "## " + title,
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        table.append("| " + " | ".join(str(value) for value in row) + " |")
    table.append("")
    return "\n".join(table)


def _frame_table(frame: pd.DataFrame) -> str:
    headers = [str(column) for column in frame.columns]
    rows = [
        tuple(_md(value) for value in record)
        for record in frame.itertuples(index=False, name=None)
    ]
    return _section("Negative sales sample", headers, rows).replace(
        "## Negative sales sample\n\n",
        "",
        1,
    )


def _example_value(series: pd.Series) -> str:
    valid = series.dropna()
    if valid.empty:
        return "(missing)"
    value = valid.iloc[0]
    if pd.api.types.is_float_dtype(series):
        return f"{float(value):.4f}".rstrip("0").rstrip(".")
    return str(value)


def _num(value: float, digits: int) -> str:
    return f"{value:,.{digits}f}"


def _md(value: object) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


if __name__ == "__main__":
    sys.exit(main())
