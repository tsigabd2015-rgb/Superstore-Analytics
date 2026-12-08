"""Clean the raw Superstore table and write processed outputs.

The original CSV and ``raw_superstore`` are read only. Cleaning restores
confirmed four-digit northeastern postal codes, trims product-name edges, and
parses dates. Financial amounts and negative-profit rows are kept as recorded.
"""

from __future__ import annotations

import csv
import hashlib
import logging
import math
import sys
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path

import pandas as pd
from sqlalchemy import Column, Date, Float, Integer, MetaData, Table, Text, create_engine, insert, text
from sqlalchemy.engine import Connection

from src.config import Settings, configure_logging
from src.data.feature_engineering import (
    DISCOUNT_BANDS,
    FEATURE_COLUMNS,
    add_features,
)

LOGGER = logging.getLogger("superstore.data")
SOURCE_FILENAME = "superstore.csv"
SOURCE_ENCODING = "latin1"
RAW_TABLE = "raw_superstore"
CLEANED_TABLE = "cleaned_superstore"
FEATURES_TABLE = "superstore_features"
CLEANED_CSV = "superstore_cleaned.csv"
FEATURES_CSV = "superstore_features.csv"
CONFLICT_CSV = "product_conflict_review.csv"
REPORT_NAME = "cleaning_report.md"
DATE_FORMAT = "%m/%d/%Y"
DATE_COLUMNS = ("Order Date", "Ship Date")
FINANCIAL_COLUMNS = ("Sales", "Profit", "Quantity", "Discount")
NORTHEAST_LEADING_ZERO_STATES = frozenset(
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
PROFILE_SHORT_RECORDS = 449
INVESTIGATION_SHORT_RECORDS = 438
NUMERIC_FEATURE_COLUMNS = ("profit_margin", "sales_per_unit")
PROTECTED_REPORTS = (
    "dataset_profile.md",
    "data_dictionary.md",
    "data_quality_investigation.md",
    "database_validation.md",
)


@dataclass(frozen=True)
class Check:
    """One pipeline validation result."""

    name: str
    passed: bool
    detail: str


@dataclass(frozen=True)
class PostalReconciliation:
    """Record and distinct-code counts for the short-postal-code discrepancy."""

    integer_short_records: int
    integer_short_distinct: int
    text_short_records: int
    text_short_distinct: int
    leading_zero_records: int
    leading_zero_distinct: int
    leading_zero_codes: tuple[str, ...]

    @property
    def records_reconcile(self) -> bool:
        return self.integer_short_records == (
            self.text_short_records + self.leading_zero_records
        )


def restore_postal_code(postal_code: str, state: str) -> str:
    """Restore a leading zero only for a confirmed four-digit northeastern code.

    Five-digit codes, including those that already start with zero, are returned
    unchanged. Four-digit codes outside the confirmed states are also unchanged.

    Args:
        postal_code: Postal code text as stored in the raw table.
        state: State on the same order line.

    Returns:
        The original postal text, or the same digits padded to five characters.
    """
    if (
        len(postal_code) == 4
        and postal_code.isdigit()
        and state in NORTHEAST_LEADING_ZERO_STATES
    ):
        return postal_code.zfill(5)
    return postal_code


def clean_frame(raw: pd.DataFrame) -> pd.DataFrame:
    """Return cleaned order lines without dropping or imputing records.

    Args:
        raw: Raw table loaded as text, one row per order line.

    Returns:
        Cleaned rows in the same order. Dates are datetimes. Postal codes and
        the other source fields remain strings.

    Raises:
        ValueError: A date does not match month/day/year.
    """
    cleaned = raw.copy()
    cleaned["Postal Code"] = pd.Series(
        (
            restore_postal_code(str(postal), str(state))
            for postal, state in zip(raw["Postal Code"], raw["State"], strict=True)
        ),
        index=raw.index,
        dtype="string",
    )
    cleaned["Product Name"] = raw["Product Name"].astype("string").str.strip()
    for column in DATE_COLUMNS:
        parsed = pd.to_datetime(raw[column], format=DATE_FORMAT, errors="coerce")
        if int(parsed.isna().sum()):
            raise ValueError(f"{column} contains a value that is not {DATE_FORMAT}.")
        cleaned[column] = parsed
    for column in FINANCIAL_COLUMNS:
        cleaned[column] = raw[column].astype("string")
    return cleaned


def product_name_conflicts(raw: pd.DataFrame) -> pd.DataFrame:
    """List source product names that share a Product ID.

    Names are not selected or merged. Frequency is the number of source rows
    for each raw Product ID and Product Name pair.

    Args:
        raw: Raw order lines.

    Returns:
        Columns ``Product ID``, ``Product Name``, and ``transaction_frequency``.
    """
    counts = (
        raw.groupby(["Product ID", "Product Name"], dropna=False)
        .size()
        .reset_index(name="transaction_frequency")
    )
    name_count = counts.groupby("Product ID")["Product Name"].transform("nunique")
    conflicts = counts.loc[name_count > 1].sort_values(
        ["Product ID", "transaction_frequency", "Product Name"],
        ascending=[True, False, True],
    )
    return conflicts.reset_index(drop=True)


def reconcile_postal_counts(csv_path: Path) -> PostalReconciliation:
    """Reconcile the profile's 449 integer observations with the 438 text rows.

    The profile counted records whose postal code is below 10,000 after Pandas
    reads the column as an integer. The investigation counted records whose
    stored text has fewer than five characters. Those are record counts, not
    distinct-code counts.

    Args:
        csv_path: Original Superstore CSV.

    Returns:
        Record and distinct-code counts for both definitions.
    """
    inferred = pd.read_csv(csv_path, encoding=SOURCE_ENCODING, usecols=["Postal Code"])
    short_integers = inferred.loc[inferred["Postal Code"] < 10_000, "Postal Code"]
    text_codes: list[str] = []
    with csv_path.open(encoding=SOURCE_ENCODING, newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            text_codes.append(row["Postal Code"])
    text_short = [code for code in text_codes if len(code) < 5]
    leading_zero = [code for code in text_codes if len(code) == 5 and code.startswith("0")]
    return PostalReconciliation(
        integer_short_records=int(short_integers.shape[0]),
        integer_short_distinct=int(short_integers.nunique()),
        text_short_records=len(text_short),
        text_short_distinct=len(set(text_short)),
        leading_zero_records=len(leading_zero),
        leading_zero_distinct=len(set(leading_zero)),
        leading_zero_codes=tuple(sorted(set(leading_zero))),
    )


def run_pipeline() -> int:
    """Clean the raw table, add features, validate, and write the Stage 2B outputs."""
    try:
        settings = Settings.from_env()
        settings.validate()
        configure_logging(settings.log_level)
        source = settings.raw_data_dir / SOURCE_FILENAME
        database = settings.database_path
        report_paths = [settings.reports_dir / name for name in PROTECTED_REPORTS]
        before_reports = {path: _fingerprint_file(path) for path in report_paths}
        before_csv = _fingerprint_file(source)
        before_raw = _table_fingerprint(database, RAW_TABLE)
        raw = _load_raw_table(database)
        reconciliation = reconcile_postal_counts(source)
        cleaned = clean_frame(raw)
        features = add_features(cleaned)
        conflicts = product_name_conflicts(raw)
        checks = _validate(raw, cleaned, features, conflicts, reconciliation)
        if all(check.passed for check in checks):
            _write_outputs(settings, cleaned, features, conflicts)
            checks.extend(_validate_stored_outputs(settings, cleaned, features))
        _confirm_sources(source, database, before_csv, before_raw, before_reports)
        report_path = settings.reports_dir / REPORT_NAME
        report_path.write_text(
            _render_report(source, database, reconciliation, cleaned, raw, features, conflicts, checks),
            encoding="utf-8",
        )
    except (OSError, ValueError, RuntimeError) as exc:
        LOGGER.error("%s", exc)
        print(f"Stage 2B failed: {exc}", file=sys.stderr)
        return 1

    print(f"Cleaned CSV: {settings.processed_data_dir / CLEANED_CSV}")
    print(f"Features CSV: {settings.features_dir / FEATURES_CSV}")
    print(f"Conflict review: {settings.reports_dir / CONFLICT_CSV}")
    print(f"Report: {report_path}")
    for check in checks:
        status = "pass" if check.passed else "fail"
        print(f"- [{status}] {check.name}: {check.detail}")
    return 0 if all(check.passed for check in checks) else 1


def main() -> int:
    """Run the Stage 2B pipeline."""
    return run_pipeline()


def _validate(
    raw: pd.DataFrame,
    cleaned: pd.DataFrame,
    features: pd.DataFrame,
    conflicts: pd.DataFrame,
    reconciliation: PostalReconciliation,
) -> list[Check]:
    padded = _padded_mask(raw)
    negative_raw = _negative_profit_ids(raw)
    negative_cleaned = _negative_profit_ids(cleaned)
    substantive_raw = _multi_name_ids(raw, trimmed=False)
    substantive_cleaned = _multi_name_ids(cleaned, trimmed=True)
    outside_band = features["discount_band"].eq("Outside 0-100%").sum()
    missing_margin = features["profit_margin"].isna().sum()
    zero_sales = int((features["Sales"].map(Decimal) == 0).sum())
    return [
        Check(
            "Postal reconciliation",
            reconciliation.records_reconcile
            and reconciliation.integer_short_records == PROFILE_SHORT_RECORDS
            and reconciliation.text_short_records == INVESTIGATION_SHORT_RECORDS,
            _reconciliation_detail(reconciliation),
        ),
        Check(
            "Row count",
            len(raw) == len(cleaned) == len(features) == 9_994,
            f"Raw={len(raw):,}; cleaned={len(cleaned):,}; features={len(features):,}.",
        ),
        Check(
            "No removed rows",
            list(raw["Row ID"]) == list(cleaned["Row ID"]) == list(features["Row ID"]),
            "Row ID values and order match the raw table.",
        ),
        Check(
            "Postal codes are strings",
            all(isinstance(value, str) for value in cleaned["Postal Code"].tolist())
            and int(cleaned["Postal Code"].str.fullmatch(r"\d{5}").sum()) == len(cleaned),
            "Every cleaned postal code is a five-digit string.",
        ),
        Check(
            "Existing five-digit codes",
            _preserved_five_digit_codes(raw, cleaned),
            "Five-digit codes, including 05408, were not changed.",
        ),
        Check(
            "Restored northeastern codes",
            int(padded.sum()) == reconciliation.text_short_records
            and _only_confirmed_codes_padded(raw, cleaned),
            f"Padded rows={int(padded.sum()):,}. No unrelated codes were inferred.",
        ),
        Check(
            "Product names",
            bool((cleaned["Product Name"] == raw["Product Name"].str.strip()).all())
            and substantive_raw == substantive_cleaned,
            f"Edge whitespace was trimmed. Conflicting Product IDs remain "
            f"{len(substantive_cleaned):,}; none were resolved.",
        ),
        Check(
            "Conflict review",
            set(conflicts["Product ID"]) == substantive_raw
            and int(conflicts["transaction_frequency"].sum())
            == int(raw["Product ID"].isin(substantive_raw).sum()),
            f"Review rows={len(conflicts):,}; Product IDs={conflicts['Product ID'].nunique():,}.",
        ),
        Check(
            "Dates",
            _dates_match_source(raw, cleaned),
            "Order Date and Ship Date parse with month/day/year and none are missing.",
        ),
        Check(
            "Financial values",
            all((cleaned[column] == raw[column]).all() for column in FINANCIAL_COLUMNS),
            "Sales, Profit, Quantity, and Discount text is unchanged.",
        ),
        Check(
            "Negative profit retained",
            negative_raw == negative_cleaned and len(negative_raw) == 1_871,
            f"Negative-profit rows={len(negative_cleaned):,}.",
        ),
        Check(
            "Features",
            int(outside_band) == 0
            and int(missing_margin) == zero_sales
            and int((features["shipping_days"] < 0).sum()) == 0
            and _features_match_formulas(features),
            f"Discount bands are within the documented boundaries. "
            f"Missing margins={int(missing_margin):,} where zero sales={zero_sales:,}.",
        ),
    ]


def _validate_stored_outputs(
    settings: Settings,
    cleaned: pd.DataFrame,
    features: pd.DataFrame,
) -> list[Check]:
    cleaned_csv = _read_csv(settings.processed_data_dir / CLEANED_CSV)
    features_csv = _read_csv(settings.features_dir / FEATURES_CSV)
    cleaned_db = _read_table(settings.database_path, CLEANED_TABLE)
    features_db = _read_table(settings.database_path, FEATURES_TABLE)
    raw_count = _table_count(settings.database_path, RAW_TABLE)
    return [
        Check(
            "CSV and SQLite cleaned table",
            cleaned_csv == cleaned_db and len(cleaned_db) == len(cleaned),
            f"Cleaned rows={len(cleaned_db):,}; exact CSV/SQLite match={cleaned_csv == cleaned_db}.",
        ),
        Check(
            "CSV and SQLite feature table",
            _frames_match(features_csv, features_db) and len(features_db) == len(features),
            f"Feature rows={len(features_db):,}; CSV/SQLite match="
            f"{_frames_match(features_csv, features_db)}.",
        ),
        Check(
            "Raw table unchanged",
            raw_count == len(cleaned),
            f"raw_superstore rows after the pipeline={raw_count:,}.",
        ),
    ]


def _write_outputs(
    settings: Settings,
    cleaned: pd.DataFrame,
    features: pd.DataFrame,
    conflicts: pd.DataFrame,
) -> None:
    cleaned_records = _export_records(cleaned)
    feature_records = _export_records(features)
    _write_csv(settings.processed_data_dir / CLEANED_CSV, list(cleaned.columns), cleaned_records)
    _write_csv(
        settings.features_dir / FEATURES_CSV,
        list(features.columns),
        feature_records,
    )
    _write_csv(
        settings.reports_dir / CONFLICT_CSV,
        ["Product ID", "Product Name", "transaction_frequency"],
        conflicts.to_dict(orient="records"),
    )
    _replace_table(settings.database_path, CLEANED_TABLE, cleaned.columns, cleaned_records)
    _replace_table(settings.database_path, FEATURES_TABLE, features.columns, feature_records)
    LOGGER.info("Wrote cleaned and feature outputs for %s rows.", len(cleaned))


def _replace_table(
    database: Path,
    table_name: str,
    columns: pd.Index,
    records: list[dict[str, object]],
) -> None:
    if table_name == RAW_TABLE:
        raise ValueError("Refusing to replace raw_superstore.")
    table = _build_table(table_name, list(columns))
    engine = create_engine(_write_url(database))
    try:
        with engine.begin() as connection:
            connection.execute(text(f'DROP TABLE IF EXISTS "{table_name}"'))
            table.create(connection)
            if records:
                connection.execute(insert(table), records)
    finally:
        engine.dispose()


def _build_table(table_name: str, columns: list[str]) -> Table:
    metadata = MetaData()
    return Table(
        table_name,
        metadata,
        *[_column(name) for name in columns],
    )


def _column(name: str) -> Column:
    if name in DATE_COLUMNS:
        return Column(name, Date(), quote=True)
    if name in {"order_year", "order_month", "order_quarter", "shipping_days"}:
        return Column(name, Integer(), quote=True)
    if name in NUMERIC_FEATURE_COLUMNS:
        return Column(name, Float(), quote=True)
    return Column(name, Text(), quote=True)


def _export_records(frame: pd.DataFrame) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    for row in frame.itertuples(index=False, name=None):
        record: dict[str, object] = {}
        for name, value in zip(frame.columns, row, strict=True):
            record[str(name)] = _python_value(value)
        records.append(record)
    return records


def _python_value(value: object) -> object:
    if value is None or value is pd.NA:
        return None
    if isinstance(value, pd.Timestamp):
        return value.date()
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, (date, datetime, int, float, str)):
        return value
    item = getattr(value, "item", None)
    if callable(item):
        converted = item()
        if isinstance(converted, pd.Timestamp):
            return converted.date()
        return converted
    return str(value)


def _write_csv(path: Path, columns: list[str], records: list[dict[str, object]]) -> None:
    if not path.parent.is_dir():
        raise OSError(f"Output directory does not exist: {path.parent}")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=columns,
            quoting=csv.QUOTE_NONNUMERIC,
            lineterminator="\n",
        )
        writer.writeheader()
        for record in records:
            writer.writerow({column: _csv_value(record[column]) for column in columns})


def _csv_value(value: object) -> object:
    if value is None:
        return ""
    if isinstance(value, date) and not isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, datetime):
        return value.date().isoformat()
    return value


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _read_table(database: Path, table_name: str) -> list[dict[str, str]]:
    engine = create_engine(_read_only_url(database))
    query = text(f'SELECT * FROM "{table_name}" ORDER BY rowid')
    try:
        with engine.connect() as connection:
            result = connection.execute(query)
            names = list(result.keys())
            return [
                {name: _stored_text(value) for name, value in zip(names, row, strict=True)}
                for row in result
            ]
    finally:
        engine.dispose()


def _stored_text(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return format(value, ".10g")
    if isinstance(value, date) and not isinstance(value, datetime):
        return value.isoformat()
    return str(value)


def _frames_match(left: list[dict[str, str]], right: list[dict[str, str]]) -> bool:
    if len(left) != len(right):
        return False
    for left_row, right_row in zip(left, right, strict=True):
        if left_row.keys() != right_row.keys():
            return False
        for column in left_row:
            if not _cells_match(column, left_row[column], right_row[column]):
                return False
    return True


def _cells_match(column: str, left: str, right: str) -> bool:
    if left == right:
        return True
    if column not in NUMERIC_FEATURE_COLUMNS or left == "" or right == "":
        return False
    return math.isclose(float(left), float(right), rel_tol=1e-9, abs_tol=1e-9)


def _load_raw_table(database: Path) -> pd.DataFrame:
    if not database.is_file():
        raise FileNotFoundError(f"Database file not found: {database}")
    engine = create_engine(_read_only_url(database))
    query = text(f'SELECT * FROM "{RAW_TABLE}" ORDER BY rowid')
    try:
        with engine.connect() as connection:
            if not _table_exists(connection, RAW_TABLE):
                raise ValueError(f"Table {RAW_TABLE} does not exist.")
            records = connection.execute(query).mappings().all()
    finally:
        engine.dispose()
    if not records:
        raise ValueError(f"Table {RAW_TABLE} contains no rows.")
    return pd.DataFrame(records).astype("string")


def _table_exists(connection: Connection, table_name: str) -> bool:
    result = connection.execute(
        text("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = :name"),
        {"name": table_name},
    )
    return result.scalar() is not None


def _table_count(database: Path, table_name: str) -> int:
    engine = create_engine(_read_only_url(database))
    try:
        with engine.connect() as connection:
            count = connection.execute(text(f'SELECT COUNT(*) FROM "{table_name}"')).scalar()
    finally:
        engine.dispose()
    return int(count or 0)


def _table_fingerprint(database: Path, table_name: str) -> str:
    rows = _read_table(database, table_name)
    payload = "\n".join(
        "|".join(row[column] for column in row) for row in rows
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _fingerprint_file(path: Path) -> str:
    if not path.is_file():
        raise FileNotFoundError(f"Required file not found: {path}")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _confirm_sources(
    source: Path,
    database: Path,
    csv_fingerprint: str,
    raw_fingerprint: str,
    report_fingerprints: dict[Path, str],
) -> None:
    if _fingerprint_file(source) != csv_fingerprint:
        raise RuntimeError(f"Original CSV changed during Stage 2B: {source}")
    if _table_fingerprint(database, RAW_TABLE) != raw_fingerprint:
        raise RuntimeError("raw_superstore changed during Stage 2B.")
    for path, fingerprint in report_fingerprints.items():
        if _fingerprint_file(path) != fingerprint:
            raise RuntimeError(f"Existing report changed during Stage 2B: {path}")


def _padded_mask(raw: pd.DataFrame) -> pd.Series:
    return pd.Series(
        (
            len(str(postal)) == 4
            and str(postal).isdigit()
            and str(state) in NORTHEAST_LEADING_ZERO_STATES
            for postal, state in zip(raw["Postal Code"], raw["State"], strict=True)
        ),
        index=raw.index,
    )


def _only_confirmed_codes_padded(raw: pd.DataFrame, cleaned: pd.DataFrame) -> bool:
    for raw_code, state, cleaned_code in zip(
        raw["Postal Code"],
        raw["State"],
        cleaned["Postal Code"],
        strict=True,
    ):
        expected = restore_postal_code(str(raw_code), str(state))
        if str(cleaned_code) != expected:
            return False
    return True


def _preserved_five_digit_codes(raw: pd.DataFrame, cleaned: pd.DataFrame) -> bool:
    five_digit = raw["Postal Code"].str.len().eq(5)
    preserved = raw.loc[five_digit, "Postal Code"].eq(cleaned.loc[five_digit, "Postal Code"])
    vermont = cleaned.loc[raw["Postal Code"].eq("05408"), "Postal Code"]
    return bool(preserved.all()) and not vermont.empty and bool(vermont.eq("05408").all())


def _dates_match_source(raw: pd.DataFrame, cleaned: pd.DataFrame) -> bool:
    for column in DATE_COLUMNS:
        parsed = pd.to_datetime(raw[column], format=DATE_FORMAT, errors="coerce")
        if int(parsed.isna().sum()) or not cleaned[column].equals(parsed):
            return False
    return True


def _negative_profit_ids(frame: pd.DataFrame) -> set[str]:
    negative = frame["Profit"].map(lambda value: Decimal(str(value)) < 0)
    return set(frame.loc[negative, "Row ID"].astype(str))


def _multi_name_ids(frame: pd.DataFrame, *, trimmed: bool) -> set[str]:
    names = frame["Product Name"].astype("string")
    if trimmed:
        names = names.str.strip()
    counts = (
        pd.DataFrame({"Product ID": frame["Product ID"].astype(str), "Product Name": names})
        .groupby("Product ID")["Product Name"]
        .nunique()
    )
    return set(counts.loc[counts > 1].index.astype(str))


def _features_match_formulas(features: pd.DataFrame) -> bool:
    expected = add_features(features.drop(columns=list(FEATURE_COLUMNS)))
    for column in FEATURE_COLUMNS:
        if column in NUMERIC_FEATURE_COLUMNS:
            continue
        if not features[column].astype(str).equals(expected[column].astype(str)):
            return False
    for column in NUMERIC_FEATURE_COLUMNS:
        left = features[column]
        right = expected[column]
        for actual, formula in zip(left, right, strict=True):
            if actual is None and formula is None:
                continue
            if actual is None or formula is None:
                return False
            if not math.isclose(float(actual), float(formula), rel_tol=1e-12, abs_tol=1e-12):
                return False
    return True


def _reconciliation_detail(reconciliation: PostalReconciliation) -> str:
    codes = ", ".join(reconciliation.leading_zero_codes) or "none"
    return (
        f"Integer records={reconciliation.integer_short_records:,} "
        f"({reconciliation.integer_short_distinct:,} distinct); "
        f"text records={reconciliation.text_short_records:,} "
        f"({reconciliation.text_short_distinct:,} distinct); "
        f"five-digit leading-zero records={reconciliation.leading_zero_records:,} "
        f"({codes})."
    )


def _render_report(
    source: Path,
    database: Path,
    reconciliation: PostalReconciliation,
    cleaned: pd.DataFrame,
    raw: pd.DataFrame,
    features: pd.DataFrame,
    conflicts: pd.DataFrame,
    checks: list[Check],
) -> str:
    padded = raw.loc[_padded_mask(raw)]
    state_counts = padded.groupby("State").size().sort_values(ascending=False)
    band_counts = features["discount_band"].value_counts()
    lines = [
        "# Superstore cleaning report",
        "",
        f"- Source CSV: `{source.as_posix()}`",
        f"- Database: `{database.as_posix()}`",
        f"- Raw table: `{RAW_TABLE}` (unchanged)",
        f"- Cleaned table: `{CLEANED_TABLE}`",
        f"- Feature table: `{FEATURES_TABLE}`",
        "",
        "## Postal-code count reconciliation",
        "",
        "The initial profile and the investigation counted records, not distinct postal codes.",
        "",
        "| Definition | Records | Distinct codes |",
        "| --- | ---: | ---: |",
        (
            "| Pandas integer value below 10,000, which produced the profile count | "
            f"{reconciliation.integer_short_records:,} | "
            f"{reconciliation.integer_short_distinct:,} |"
        ),
        (
            "| Stored text shorter than five digits, which produced the investigation count | "
            f"{reconciliation.text_short_records:,} | "
            f"{reconciliation.text_short_distinct:,} |"
        ),
        (
            "| Five-digit text that still has a leading zero | "
            f"{reconciliation.leading_zero_records:,} | "
            f"{reconciliation.leading_zero_distinct:,} |"
        ),
        "",
        (
            f"{reconciliation.integer_short_records:,} = "
            f"{reconciliation.text_short_records:,} + "
            f"{reconciliation.leading_zero_records:,}. "
            "The 11-record gap is Burlington, Vermont `05408`. "
            "It is already five characters. Reading it as an integer drops the leading zero, "
            "so the profile included those 11 records in 449. "
            "The 51 four-digit codes plus the integer form 5408 make 52 distinct integer codes."
        ),
        "",
        "## Cleaning applied",
        "",
        "No rows were deleted. Sales, Profit, Quantity, and Discount were not modified. "
        "Negative-profit transactions were retained. The 32 conflicting Product IDs were not resolved.",
        "",
        f"Postal codes remain strings. Leading zeros were restored on "
        f"{len(padded):,} four-digit codes in confirmed northeastern states:",
        "",
        "| State | Rows padded |",
        "| --- | ---: |",
    ]
    for state, count in state_counts.items():
        lines.append(f"| {_md(state)} | {int(count):,} |")
    lines.extend(
        [
            "",
            "Codes that were already five digits, including `05408`, were not changed. "
            "Four-digit codes outside these states would have been left unchanged; none were present.",
            "",
            "Product names lost leading and trailing spaces only. "
            f"The conflict review has {conflicts['Product ID'].nunique():,} Product IDs and "
            f"{len(conflicts):,} name rows in `reports/{CONFLICT_CSV}`.",
            "",
            "Order Date and Ship Date were parsed with `%m/%d/%Y` into dates in the processed outputs. "
            "The original CSV still contains the source date text.",
            "",
            "## Feature definitions",
            "",
            "| Feature | Definition |",
            "| --- | --- |",
            "| order_year | Year of Order Date |",
            "| order_month | Month number of Order Date |",
            "| order_quarter | Calendar quarter of Order Date |",
            "| order_month_name | English month name of Order Date |",
            "| shipping_days | Ship Date minus Order Date, in days |",
            "| profit_margin | Profit divided by Sales; missing when Sales is zero |",
            "| sales_per_unit | Sales divided by Quantity; missing when Quantity is zero |",
            "| discount_band | Band below; upper bounds are inclusive |",
            "",
            "Discount band boundaries:",
            "",
            "| Band | Lower bound | Upper bound |",
            "| --- | ---: | ---: |",
            *[
                (
                    f"| {band} | 0 | 0 |"
                    if lower == upper
                    else f"| {band} | greater than {lower} | {upper} |"
                )
                for band, lower, upper in DISCOUNT_BANDS
            ],
            "",
            "Rows by discount band:",
            "",
            "| Band | Rows |",
            "| --- | ---: |",
        ]
    )
    for band, _lower, _upper in DISCOUNT_BANDS:
        lines.append(f"| {band} | {int(band_counts.get(band, 0)):,} |")
    lines.extend(
        [
            "",
            "## Validation",
            "",
            "| Check | Result | Detail |",
            "| --- | --- | --- |",
        ]
    )
    for check in checks:
        result = "pass" if check.passed else "fail"
        lines.append(f"| {check.name} | {result} | {_md(check.detail)} |")
    lines.extend(
        [
            "",
            "## Outputs",
            "",
            "- `data/processed/superstore_cleaned.csv`",
            "- `data/features/superstore_features.csv`",
            "- `reports/product_conflict_review.csv`",
            "- SQLite `cleaned_superstore`",
            "- SQLite `superstore_features`",
            "",
            "The feature outputs contain the cleaned columns plus the derived columns. "
            "Postal codes are quoted text in the CSV files so a leading zero is not dropped on read.",
            "",
        ]
    )
    return "\n".join(lines)


def _read_only_url(database: Path) -> str:
    return "sqlite:///file:" + database.resolve().as_posix() + "?mode=ro&uri=true"


def _write_url(database: Path) -> str:
    return "sqlite:///" + database.resolve().as_posix()


def _md(value: object) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


if __name__ == "__main__":
    sys.exit(main())
