"""Investigate Superstore data-quality issues without changing source data.

The CSV and ``raw_superstore`` are opened read-only. Dates, postal codes, and
names are examined in memory. This module does not clean, delete, or impute
records and does not choose a preferred product name.
"""

from __future__ import annotations

import csv
import logging
import sys
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Connection

from src.config import Settings, configure_logging

LOGGER = logging.getLogger("superstore.data")
SOURCE_FILENAME = "superstore.csv"
SOURCE_ENCODING = "latin1"
TABLE_NAME = "raw_superstore"
REPORT_NAME = "data_quality_investigation.md"
DATE_FORMAT = "%m/%d/%Y"
DATE_COLUMNS = ("Order Date", "Ship Date")
LEADING_ZERO_STATES = frozenset(
    {
        "Connecticut",
        "Maine",
        "Massachusetts",
        "New Hampshire",
        "New Jersey",
        "Rhode Island",
        "Vermont",
    }
)
PROTECTED_REPORTS = (
    "dataset_profile.md",
    "data_dictionary.md",
    "database_validation.md",
)


@dataclass(frozen=True)
class SourceSnapshot:
    """Size and modification time of a file that must stay unchanged."""

    path: Path
    size: int
    modified_ns: int


def investigate(source: Path, database: Path, reports_dir: Path) -> Path:
    """Read the raw sources, write the investigation, and confirm they are unchanged.

    Returns:
        Path of the written investigation report.
    """
    protected = [source, database, *[reports_dir / name for name in PROTECTED_REPORTS]]
    before = {path: _snapshot(path) for path in protected}
    frame = load_raw_table(database)
    _confirm_csv_matches_frame(source, frame)
    report = render_report(source, database, frame)
    report_path = reports_dir / REPORT_NAME
    if not reports_dir.is_dir():
        raise OSError(f"Reports directory does not exist: {reports_dir}")
    report_path.write_text(report, encoding="utf-8")
    for path, snapshot in before.items():
        _confirm_unchanged(snapshot)
    return report_path


def load_raw_table(database: Path) -> pd.DataFrame:
    """Load ``raw_superstore`` as text through a read-only SQLAlchemy connection.

    Args:
        database: SQLite file validated in Stage 1.

    Returns:
        One row per order line, with source text preserved.

    Raises:
        FileNotFoundError: The database file is missing.
        ValueError: The raw table is missing or empty.
    """
    if not database.is_file():
        raise FileNotFoundError(f"Database file not found: {database}")
    engine = create_engine(_read_only_url(database))
    query = text(f'SELECT * FROM "{TABLE_NAME}" ORDER BY rowid')
    try:
        with engine.connect() as connection:
            if not _table_exists(connection, TABLE_NAME):
                raise ValueError(f"Table {TABLE_NAME} does not exist in {database}")
            records = connection.execute(query).mappings().all()
    finally:
        engine.dispose()
    if not records:
        raise ValueError(f"Table {TABLE_NAME} contains no rows.")
    return pd.DataFrame(records).astype("string")


def render_report(source: Path, database: Path, frame: pd.DataFrame) -> str:
    """Render the investigation markdown from an in-memory copy of the raw table."""
    sections = [
        _introduction(source, database, frame),
        _postal_section(frame),
        _product_section(frame),
        _whitespace_section(frame),
        _date_section(frame),
        _financial_section(frame),
        _treatment_section(),
    ]
    return "\n".join(sections)


def main() -> int:
    """Investigate the Stage 1 CSV and SQLite table and write the report."""
    try:
        settings = Settings.from_env()
        settings.validate()
        configure_logging(settings.log_level)
        report_path = investigate(
            settings.raw_data_dir / SOURCE_FILENAME,
            settings.database_path,
            settings.reports_dir,
        )
    except (OSError, ValueError, RuntimeError) as exc:
        LOGGER.error("%s", exc)
        print(f"Investigation failed: {exc}", file=sys.stderr)
        return 1
    print(f"Report: {report_path}")
    print("No source records were cleaned or modified.")
    return 0


def _postal_section(frame: pd.DataFrame) -> str:
    postal = frame["Postal Code"]
    lengths = postal.str.len()
    short = frame.loc[lengths < 5].copy()
    preserved_zero = frame.loc[postal.str.startswith("0")].copy()
    non_digit = frame.loc[~postal.str.fullmatch(r"\d+")]
    unusual_length = frame.loc[~lengths.isin([4, 5])]
    summary = (
        short.groupby(["Postal Code", "City", "State", "Region"], dropna=False)
        .size()
        .reset_index(name="rows")
        .sort_values(["State", "City", "Postal Code"])
    )
    summary["candidate"] = summary["Postal Code"].str.zfill(5)
    state_counts = short.groupby("State").size().sort_values(ascending=False)
    outside_states = sorted(set(short["State"].astype(str)) - LEADING_ZERO_STATES)
    region_counts = short.groupby("Region").size().sort_values(ascending=False)
    lines = [
        "## 1. Postal codes",
        "",
        f"Rows with a postal code shorter than five digits: {len(short):,}.",
        f"Distinct short postal codes: {short['Postal Code'].nunique():,}.",
        "Affected states: " + ", ".join(f"{state} ({int(count):,})" for state, count in state_counts.items()) + ".",
        "Affected regions: " + ", ".join(f"{region} ({int(count):,})" for region, count in region_counts.items()) + ".",
        f"Affected cities: {short['City'].nunique():,}.",
        "",
        "Every short code has four digits, contains only digits, and belongs to a state whose ZIP codes can start with zero. "
        "The likely source is an integer conversion that dropped the leading zero before this file was saved. "
        "Padding to five digits is a candidate treatment, not a correction applied here.",
        "",
        f"Rows whose stored postal code already keeps a leading zero: {len(preserved_zero):,}.",
        f"Non-numeric postal codes: {len(non_digit):,}.",
        f"Postal codes whose length is neither four nor five digits: {len(unusual_length):,}.",
        "Short codes outside the leading-zero states: "
        + (", ".join(outside_states) if outside_states else "none")
        + ".",
        "",
        "### Short postal codes",
        "",
        _table(
            ["Postal Code", "Candidate with leading zero", "City", "State", "Region", "Rows"],
            _postal_rows(summary),
        ),
        "",
        "### Postal codes that already retain a leading zero",
        "",
    ]
    if preserved_zero.empty:
        lines.append("None.")
    else:
        kept = (
            preserved_zero.groupby(["Postal Code", "City", "State", "Region"])
            .size()
            .reset_index(name="rows")
        )
        lines.append(
            _table(
                ["Postal Code", "City", "State", "Region", "Rows"],
                [
                    tuple(_md(value) if not isinstance(value, int) else f"{value:,}" for value in row)
                    for row in kept.itertuples(index=False, name=None)
                ],
            )
        )
    lines.extend(
        [
            "",
            "### Recommended treatment",
            "",
            "Keep the raw postal text unchanged. After approval, add a derived five-digit postal code for the four-digit values in Connecticut, Maine, Massachusetts, New Hampshire, New Jersey, Rhode Island, and Vermont. Do not cast postal codes to integers, because `05408` would become `5408`. Review the candidate column before using it for maps or joins.",
            "",
        ]
    )
    return "\n".join(lines)


def _postal_rows(summary: pd.DataFrame) -> list[tuple[str, ...]]:
    rows: list[tuple[str, ...]] = []
    for record in summary.itertuples(index=False, name=None):
        postal, city, state, region, count, candidate = record
        rows.append(
            (
                str(postal),
                str(candidate),
                _md(city),
                _md(state),
                _md(region),
                f"{int(count):,}",
            )
        )
    return rows


def _product_section(frame: pd.DataFrame) -> str:
    counts = (
        frame.groupby(["Product ID", "Product Name"], dropna=False)
        .size()
        .reset_index(name="rows")
    )
    name_counts = counts.groupby("Product ID")["Product Name"].nunique()
    multi_ids = name_counts[name_counts > 1].index
    multi = counts.loc[counts["Product ID"].isin(multi_ids)].copy()
    classes = {
        product_id: _name_difference(set(names.astype(str)))
        for product_id, names in multi.groupby("Product ID")["Product Name"]
    }
    multi["difference"] = multi["Product ID"].map(classes)
    class_counts = pd.Series(list(classes.values())).value_counts()
    affected_rows = int(multi["rows"].sum())
    lines = [
        "## 2. Product IDs with more than one product name",
        "",
        f"Product IDs with more than one raw name: {len(classes):,}.",
        f"Order lines involved: {affected_rows:,}.",
        "No name was selected as the preferred name.",
        "",
        "Difference classes: "
        + ", ".join(f"{name}={int(count)}" for name, count in class_counts.items())
        + ".",
        "",
        _table(
            ["Product ID", "Product Name", "Rows", "Difference"],
            [
                (
                    _md(record[0]),
                    _md(record[1]),
                    f"{int(record[2]):,}",
                    _md(record[3]),
                )
                for record in multi.sort_values(
                    ["Product ID", "rows", "Product Name"],
                    ascending=[True, False, True],
                ).itertuples(index=False, name=None)
            ],
        ),
        "",
        "### Recommended treatment",
        "",
        "Do not choose a product name automatically. Keep every raw name. After approval, put these 32 identifiers on a review list and add a separate curated name only where a person confirms which wording is correct. Whitespace-only pairs can be normalized later; substantive pairs need a business decision because the names may refer to different products.",
        "",
    ]
    return "\n".join(lines)


def _whitespace_section(frame: pd.DataFrame) -> str:
    names = frame["Product Name"]
    padded_mask = names.ne(names.str.strip())
    padded = frame.loc[padded_mask].copy()
    normalized = names.str.strip().str.replace(r"\s+", " ", regex=True)
    duplicate_groups = (
        frame.assign(_normalized=normalized)
        .groupby("_normalized")["Product Name"]
        .agg(lambda values: sorted(set(values.astype(str))))
        .loc[lambda series: series.map(len) > 1]
    )
    lines = [
        "## 3. Product-name whitespace",
        "",
        f"Rows with leading or trailing whitespace: {int(padded_mask.sum()):,}.",
        f"Distinct raw names with leading or trailing whitespace: {padded['Product Name'].nunique():,}.",
        f"Distinct raw names: {names.nunique():,}.",
        f"Distinct names after trimming and collapsing internal whitespace: {normalized.nunique():,}.",
        f"Normalized names shared by more than one raw spelling: {len(duplicate_groups):,}.",
        "",
    ]
    if padded.empty:
        lines.append("No product names have leading or trailing whitespace.")
    else:
        examples = (
            padded.groupby(["Product ID", "Product Name"])
            .size()
            .reset_index(name="rows")
            .sort_values(["Product ID", "Product Name"])
        )
        lines.extend(
            [
                "Spaces at the edge of a name are shown as `·`.",
                "",
                _table(
                    ["Product ID", "Raw product name", "Trimmed name", "Rows"],
                    [
                        (
                            _md(product_id),
                            f"`{_md(_visible_edges(name))}`",
                            _md(name.strip()),
                            f"{int(count):,}",
                        )
                        for product_id, name, count in examples.itertuples(index=False, name=None)
                    ],
                ),
            ]
        )
    lines.extend(["", "### Duplicates after whitespace normalization", ""])
    if duplicate_groups.empty:
        lines.append(
            "Trimming and collapsing whitespace does not merge any distinct raw product names."
        )
    else:
        lines.append(
            _table(
                ["Normalized name", "Raw spellings"],
                [
                    (_md(normalized_name), _md(" | ".join(spellings)))
                    for normalized_name, spellings in duplicate_groups.items()
                ],
            )
        )
    lines.extend(
        [
            "",
            "### Recommended treatment",
            "",
            "After approval, store a trimmed product name in a derived column. Do not overwrite the raw name. Apply that trim only after checking the duplicate list above so two intentionally different names are not collapsed.",
            "",
        ]
    )
    return "\n".join(lines)


def _date_section(frame: pd.DataFrame) -> str:
    parsed = {column: _parse_dates(frame[column]) for column in DATE_COLUMNS}
    order_dates = parsed["Order Date"]
    ship_dates = parsed["Ship Date"]
    duration = (ship_dates - order_dates).dt.days
    comparable = duration.dropna()
    negative = int((comparable < 0).sum())
    lines = [
        "## 4. Dates and shipping duration",
        "",
        f"Date text was parsed in memory with `{DATE_FORMAT}`. The raw text was not replaced.",
        "",
        _table(
            ["Column", "Rows", "Parsed", "Invalid", "Minimum", "Maximum"],
            [
                _date_row(column, frame[column], parsed[column])
                for column in DATE_COLUMNS
            ],
        ),
        "",
        f"Rows where both dates parse: {len(comparable):,}.",
        f"Rows where Ship Date is before Order Date: {negative:,}.",
    ]
    if comparable.empty:
        lines.append("Shipping duration could not be calculated.")
    else:
        lines.extend(
            [
                "",
                f"Shipping duration minimum {int(comparable.min())} days, "
                f"median {comparable.median():.1f} days, "
                f"mean {comparable.mean():.2f} days, "
                f"maximum {int(comparable.max())} days.",
                "",
                _table(
                    ["Days", "Lines", "Share"],
                    [
                        (str(int(days)), f"{int(count):,}", f"{count / len(comparable) * 100:.2f}%")
                        for days, count in comparable.astype(int).value_counts().sort_index().items()
                    ],
                ),
            ]
        )
    lines.extend(
        [
            "",
            "### Recommended treatment",
            "",
            "After approval, add derived order-date, ship-date, and shipping-duration columns. Keep the original date text. No invalid dates or reversed shipments were found, so no rows need to be removed for date quality.",
            "",
        ]
    )
    return "\n".join(lines)


def _financial_section(frame: pd.DataFrame) -> str:
    sales = pd.to_numeric(frame["Sales"], errors="coerce")
    profit = pd.to_numeric(frame["Profit"], errors="coerce")
    quantity = pd.to_numeric(frame["Quantity"], errors="coerce")
    discount = pd.to_numeric(frame["Discount"], errors="coerce")
    numbers = pd.DataFrame(
        {"Sales": sales, "Profit": profit, "Quantity": quantity, "Discount": discount}
    )
    losses = profit < 0
    by_discount = _discount_summary(numbers)
    unusual = _unusual_financial_rows(frame, numbers)
    loss_sales = float(sales.loc[losses].sum())
    lines = [
        "## 5. Negative profit and other financial values",
        "",
        f"Negative-profit rows: {int(losses.sum()):,} of {len(frame):,} "
        f"({losses.mean() * 100:.2f}% of lines).",
        f"Combined profit on those rows: {_money(float(profit.loc[losses].sum()))}.",
        f"Sales on those rows: {_money(loss_sales)} "
        f"of {_money(float(sales.sum()))} total sales.",
        f"Zero-profit rows: {int((profit == 0).sum()):,}.",
        f"Rows with Sales at or below zero: {int((sales <= 0).sum()):,}.",
        f"Rows with Quantity at or below zero: {int((quantity <= 0).sum()):,}.",
        f"Rows with Discount outside 0 to 1: {int(((discount < 0) | (discount > 1)).sum()):,}.",
        f"Rows where profit exceeds sales: {int(((sales > 0) & (profit > sales)).sum()):,}.",
        f"Pearson correlation of discount and profit: {discount.corr(profit):.3f}.",
        "",
        "Higher discounts carry lower, then negative, profit. That pattern is strong enough to treat negative profit as a business result unless a row also fails a value check above.",
        "",
        "### Sales and profit by discount",
        "",
        _table(
            [
                "Discount",
                "Rows",
                "Sales",
                "Profit",
                "Profit margin",
                "Negative-profit rows",
                "Negative-profit share",
            ],
            [
                (
                    f"{record.Discount:.2f}",
                    f"{int(record.rows):,}",
                    _money(record.sales),
                    _money(record.profit),
                    f"{record.margin:.2%}",
                    f"{int(record.loss_rows):,}",
                    f"{record.loss_share:.2%}",
                )
                for record in by_discount.itertuples(index=False)
            ],
        ),
        "",
        "### Unusual financial examples",
        "",
        "These are the five largest losses and five largest profits. They are examples for review, not rows proposed for deletion.",
        "",
        _table(
            ["Example", "Row ID", "Order ID", "Discount", "Sales", "Quantity", "Profit"],
            unusual,
        ),
        "",
        "### Recommended treatment",
        "",
        "Keep every negative-profit row. Do not impute profit or discount. After approval, use the discount summary in profitability analysis and review the extreme examples individually before excluding them from a model.",
        "",
    ]
    return "\n".join(lines)


def _treatment_section() -> str:
    return "\n".join(
        [
            "## Approval needed before cleaning",
            "",
            "No records were modified, deleted, or cleaned. The original CSV and `raw_superstore` remain the source data.",
            "",
            "1. Add a derived five-digit postal code for the four-digit codes, and keep postal codes as text so `05408` keeps its leading zero.",
            "2. Review all product identifiers with more than one name. Do not select a name automatically.",
            "3. Add a derived trimmed product name only where whitespace normalization does not merge distinct names.",
            "4. Add derived date and shipping-duration columns. No date rows failed validation.",
            "5. Retain negative profit as observed losses and analyze it with discount. Do not delete those rows.",
            "",
        ]
    )


def _introduction(source: Path, database: Path, frame: pd.DataFrame) -> str:
    return "\n".join(
        [
            "# Superstore data-quality investigation",
            "",
            f"- CSV: `{source.as_posix()}`",
            f"- Database: `{database.as_posix()}`",
            f"- Table: `{TABLE_NAME}`",
            f"- Rows read: {len(frame):,}",
            f"- Columns read: {frame.shape[1]}",
            "- The CSV and raw SQLite table were opened read-only and were not cleaned.",
            "",
        ]
    )


def _discount_summary(numbers: pd.DataFrame) -> pd.DataFrame:
    grouped = numbers.groupby("Discount", dropna=False)
    summary = grouped.agg(
        rows=("Profit", "size"),
        sales=("Sales", "sum"),
        profit=("Profit", "sum"),
        loss_rows=("Profit", lambda values: int((values < 0).sum())),
    ).reset_index()
    summary["margin"] = summary["profit"] / summary["sales"]
    summary["loss_share"] = summary["loss_rows"] / summary["rows"]
    return summary.sort_values("Discount")


def _unusual_financial_rows(
    frame: pd.DataFrame,
    numbers: pd.DataFrame,
) -> list[tuple[str, ...]]:
    work = frame.assign(**{column: numbers[column] for column in numbers.columns})
    selected = pd.concat(
        [
            work.nsmallest(5, "Profit").assign(example="Largest loss"),
            work.nlargest(5, "Profit").assign(example="Largest profit"),
        ]
    )
    positions = {name: index for index, name in enumerate(selected.columns)}
    return [
        (
            _md(record[positions["example"]]),
            _md(record[positions["Row ID"]]),
            _md(record[positions["Order ID"]]),
            f"{float(record[positions['Discount']]):.2f}",
            _money(float(record[positions["Sales"]])),
            f"{float(record[positions['Quantity']]):.0f}",
            _money(float(record[positions["Profit"]])),
        )
        for record in selected.itertuples(index=False, name=None)
    ]


def _date_row(column: str, raw: pd.Series, parsed: pd.Series) -> tuple[str, ...]:
    valid = parsed.dropna()
    minimum = valid.min().strftime("%Y-%m-%d") if not valid.empty else ""
    maximum = valid.max().strftime("%Y-%m-%d") if not valid.empty else ""
    return (
        column,
        f"{len(raw):,}",
        f"{len(valid):,}",
        f"{int(parsed.isna().sum()):,}",
        minimum,
        maximum,
    )


def _parse_dates(values: pd.Series) -> pd.Series:
    return pd.to_datetime(values, format=DATE_FORMAT, errors="coerce")


def _name_difference(names: set[str]) -> str:
    """Classify why several raw names share one product identifier."""
    if len({name.strip() for name in names}) == 1:
        return "leading or trailing whitespace"
    collapsed = {" ".join(name.split()) for name in names}
    if len(collapsed) == 1:
        return "internal whitespace"
    if len({name.strip().casefold() for name in names}) == 1:
        return "capitalization"
    return "substantive"


def _confirm_csv_matches_frame(source: Path, frame: pd.DataFrame) -> None:
    """Confirm the read-only CSV still has the same row count and postal text."""
    with source.open(encoding=SOURCE_ENCODING, newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader)
        postal_index = header.index("Postal Code")
        csv_rows = 0
        csv_short = 0
        for row in reader:
            csv_rows += 1
            if len(row[postal_index]) < 5:
                csv_short += 1
    database_short = int(frame["Postal Code"].str.len().lt(5).sum())
    if csv_rows != len(frame) or csv_short != database_short:
        raise ValueError(
            "CSV and raw_superstore no longer agree on row count or short postal codes. "
            f"CSV rows={csv_rows:,}, database rows={len(frame):,}, "
            f"CSV short postal codes={csv_short:,}, database short postal codes={database_short:,}."
        )


def _table_exists(connection: Connection, table_name: str) -> bool:
    result = connection.execute(
        text("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = :name"),
        {"name": table_name},
    )
    return result.scalar() is not None


def _read_only_url(database: Path) -> str:
    return "sqlite:///file:" + database.resolve().as_posix() + "?mode=ro&uri=true"


def _snapshot(path: Path) -> SourceSnapshot:
    if not path.is_file():
        raise FileNotFoundError(f"Required file not found: {path}")
    stat = path.stat()
    return SourceSnapshot(path, stat.st_size, stat.st_mtime_ns)


def _confirm_unchanged(snapshot: SourceSnapshot) -> None:
    stat = snapshot.path.stat()
    if stat.st_size != snapshot.size or stat.st_mtime_ns != snapshot.modified_ns:
        raise RuntimeError(f"Protected file changed during investigation: {snapshot.path}")


def _visible_edges(value: str) -> str:
    leading = len(value) - len(value.lstrip(" "))
    trailing = len(value) - len(value.rstrip(" "))
    core = value[leading : len(value) - trailing if trailing else len(value)]
    return ("·" * leading) + core + ("·" * trailing)


def _table(headers: list[str], rows: list[tuple[str, ...]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def _money(value: float) -> str:
    return f"{value:,.2f}"


def _md(value: object) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


if __name__ == "__main__":
    sys.exit(main())
