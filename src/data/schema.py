"""Canonical schema for transaction-level retail uploads.

One row is one order line, not necessarily a whole order. The original uploaded
columns are never renamed or overwritten. Profit is not calculated from sales
and cost. ``order_date`` and ``sales`` block a dataset. ``order_id`` and
``profit`` are conditional. Every other canonical field is optional.

Date text is accepted only when it is unambiguous or the caller supplies
``MM/DD/YYYY``, ``DD/MM/YYYY``, or ``YYYY-MM-DD``. The Sample Superstore
cleaning script keeps its own month/day/year rule.
"""

from __future__ import annotations

import logging
import math
import re
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal, InvalidOperation
from enum import Enum
from typing import Mapping, Sequence

import pandas as pd

LOGGER = logging.getLogger("superstore.data")

GRAIN_DESCRIPTION = (
    "The first schema version targets transaction or order-line retail data: "
    "one row is one line of a sale, not necessarily a whole order. "
    "Datasets that contain one row per order are not assumed."
)
REQUIRED_FIELDS = ("order_date", "sales")
CONDITIONAL_FIELDS = ("order_id", "profit")
IDENTIFIER_FIELDS = ("order_id", "customer_id", "product_id", "postal_code")
DETAIL_LIMIT = 20
EXPLICIT_DATE_FORMATS = (
    ("MM/DD/YYYY", "%m/%d/%Y"),
    ("DD/MM/YYYY", "%d/%m/%Y"),
    ("YYYY-MM-DD", "%Y-%m-%d"),
)

# Generic names that retailers use for more than one canonical field.
# They are never selected automatically.
AMBIGUOUS_NAMES: dict[str, tuple[str, ...]] = {
    "date": ("order_date", "ship_date"),
    "amount": ("sales", "cost"),
}


class FieldType(str, Enum):
    """Storage type for a canonical field."""

    STRING = "string"
    DATE = "date"
    DECIMAL = "decimal"


class FieldRole(str, Enum):
    """How a missing canonical field affects a mapped dataset."""

    REQUIRED = "required"
    CONDITIONAL = "conditional"
    OPTIONAL = "optional"


@dataclass(frozen=True)
class FieldSpec:
    """Metadata for one canonical retail field."""

    name: str
    data_type: FieldType
    required: bool
    description: str
    analytics: tuple[str, ...]
    aliases: tuple[str, ...]

    @property
    def role(self) -> FieldRole:
        """Return whether the field blocks a dataset or only some measures."""
        if self.required:
            return FieldRole.REQUIRED
        if self.name in CONDITIONAL_FIELDS:
            return FieldRole.CONDITIONAL
        return FieldRole.OPTIONAL


@dataclass(frozen=True)
class ColumnMapping:
    """An unambiguous match from an uploaded column to a canonical field."""

    source_column: str
    canonical_field: str


@dataclass(frozen=True)
class AmbiguousMapping:
    """A match that needs a person to choose the column or field."""

    source_columns: tuple[str, ...]
    canonical_fields: tuple[str, ...]
    message: str


@dataclass(frozen=True)
class MappingSuggestion:
    """Suggested, ambiguous, and unmatched uploaded columns."""

    accepted: tuple[ColumnMapping, ...]
    ambiguous: tuple[AmbiguousMapping, ...]
    unmapped: tuple[str, ...]


@dataclass(frozen=True)
class ValidationMessage:
    """A message suitable for a later Streamlit validation panel."""

    level: str
    code: str
    field: str | None
    message: str


@dataclass(frozen=True)
class SchemaValidation:
    """Validation outcome. The canonical frame is a copy, not the upload."""

    messages: tuple[ValidationMessage, ...]
    canonical_frame: pd.DataFrame | None

    @property
    def ok(self) -> bool:
        """Return whether the upload has no error-level messages."""
        return not any(message.level == "error" for message in self.messages)


CANONICAL_FIELDS: tuple[FieldSpec, ...] = (
    FieldSpec(
        "order_id",
        FieldType.STRING,
        False,
        "Conditional order identifier. Several lines may share one value. Order counts need it.",
        ("order counts", "average order value", "order-level shipping"),
        ("Order ID", "Invoice Number", "Transaction ID", "Order Number"),
    ),
    FieldSpec(
        "order_date",
        FieldType.DATE,
        True,
        "Required date of the order line. Sales analysis needs it.",
        ("sales trends", "seasonality", "year-over-year comparison"),
        ("Order Date", "Transaction Date", "Purchase Date", "Invoice Date"),
    ),
    FieldSpec(
        "ship_date",
        FieldType.DATE,
        False,
        "Date the line shipped.",
        ("shipping duration",),
        ("Ship Date", "Shipping Date", "Dispatch Date"),
    ),
    FieldSpec(
        "ship_mode",
        FieldType.STRING,
        False,
        "Shipping service selected for the line.",
        ("ship-mode performance",),
        ("Ship Mode", "Shipping Mode", "Shipping Method"),
    ),
    FieldSpec(
        "customer_id",
        FieldType.STRING,
        False,
        "Stable customer identifier.",
        ("unique customers", "repeat purchase", "RFM"),
        ("Customer ID", "Client ID", "Customer Number", "Client Code", "Buyer ID", "Account Number"),
    ),
    FieldSpec(
        "customer_name",
        FieldType.STRING,
        False,
        "Customer display name. Not used as the customer key.",
        ("customer labels",),
        ("Customer Name", "Client Name"),
    ),
    FieldSpec(
        "segment",
        FieldType.STRING,
        False,
        "Customer or market segment.",
        ("segment performance",),
        ("Segment", "Customer Segment"),
    ),
    FieldSpec(
        "country",
        FieldType.STRING,
        False,
        "Country of the sale.",
        ("country performance",),
        ("Country",),
    ),
    FieldSpec(
        "city",
        FieldType.STRING,
        False,
        "City of the sale.",
        ("city performance",),
        ("City",),
    ),
    FieldSpec(
        "state",
        FieldType.STRING,
        False,
        "State or province of the sale.",
        ("state performance",),
        ("State", "Province"),
    ),
    FieldSpec(
        "postal_code",
        FieldType.STRING,
        False,
        "Postal or ZIP code. Preserved as text so leading zeros are not dropped.",
        ("postal geography",),
        ("Postal Code", "Postcode", "Zip Code", "ZIP"),
    ),
    FieldSpec(
        "region",
        FieldType.STRING,
        False,
        "Sales region.",
        ("regional performance",),
        ("Region",),
    ),
    FieldSpec(
        "product_id",
        FieldType.STRING,
        False,
        "Product or SKU identifier.",
        ("product identity",),
        ("Product ID", "SKU", "Item ID"),
    ),
    FieldSpec(
        "product_name",
        FieldType.STRING,
        False,
        "Product description.",
        ("product rankings",),
        ("Product Name", "Item Name", "Item Description"),
    ),
    FieldSpec(
        "category",
        FieldType.STRING,
        False,
        "Top-level product category.",
        ("category performance",),
        ("Category", "Product Category", "Product Group", "Merchandise Category", "Department"),
    ),
    FieldSpec(
        "sub_category",
        FieldType.STRING,
        False,
        "Product category below category.",
        ("sub-category performance",),
        ("Sub-Category", "Sub Category", "Subcategory"),
    ),
    FieldSpec(
        "sales",
        FieldType.DECIMAL,
        True,
        "Required line sales amount. It is not derived from quantity, cost, or profit.",
        ("sales totals", "average order value", "profit margin when profit is present"),
        ("Sales", "Revenue", "Net Revenue", "Sales Amount", "Total Sales"),
    ),
    FieldSpec(
        "quantity",
        FieldType.DECIMAL,
        False,
        "Units on the line.",
        ("unit sales", "sales per unit"),
        ("Quantity", "Units Sold", "Qty"),
    ),
    FieldSpec(
        "discount",
        FieldType.DECIMAL,
        False,
        "Discount as recorded by the retailer. Its scale is not interpreted yet.",
        ("discount analysis",),
        ("Discount",),
    ),
    FieldSpec(
        "profit",
        FieldType.DECIMAL,
        False,
        "Conditional recorded line profit. It is not calculated from sales or cost.",
        ("profit", "aggregate margin"),
        ("Profit", "Gross Profit", "Net Income"),
    ),
    FieldSpec(
        "cost",
        FieldType.DECIMAL,
        False,
        "Recorded cost. Its meaning is not validated yet, and it is not used to calculate profit.",
        ("later cost analysis",),
        ("Cost", "Total Cost", "Cost Amount"),
    ),
)

_FIELDS_BY_NAME = {field.name: field for field in CANONICAL_FIELDS}


@dataclass(frozen=True)
class SectionRequirement:
    """Fields one dashboard section uses.

    ``all_of`` must be mapped before that section can calculate. ``any_of``
    means at least one listed field is enough. ``conditional_fields`` add
    measures and do not block the section when they are absent. This catalog
    documents the existing analytics. It does not calculate them.
    """

    section: str
    all_of: tuple[str, ...]
    any_of: tuple[str, ...]
    conditional_fields: tuple[str, ...]
    note: str


SECTION_REQUIREMENTS: tuple[SectionRequirement, ...] = (
    SectionRequirement(
        "Overview",
        ("order_date", "sales"),
        (),
        ("profit", "order_id", "customer_id", "segment", "discount", "category", "region"),
        "The date filter and sales total need order_date and sales. Profit, margin, order counts, customers, and mix charts appear when their fields are mapped.",
    ),
    SectionRequirement(
        "Sales",
        ("order_date", "sales"),
        (),
        ("profit", "order_id", "segment", "quantity"),
        "Sales trends need order_date and sales. Average order value needs order_id. Profit trend and margin need profit.",
    ),
    SectionRequirement(
        "Products",
        ("sales",),
        ("product_id", "product_name", "category"),
        ("profit", "sub_category", "order_id"),
        "Category mix can use category. Product rankings need product_id or product_name. Loss lists need profit.",
    ),
    SectionRequirement(
        "Customers",
        ("customer_id", "order_date", "sales"),
        (),
        ("order_id", "profit", "customer_name"),
        "Customer rankings need customer_id. Repeat purchase and RFM also need order_id. Profit contribution needs profit.",
    ),
    SectionRequirement(
        "Regions",
        ("sales",),
        ("country", "region", "state", "city"),
        ("profit", "order_id", "postal_code"),
        "Whichever place fields are mapped can be ranked. Margin needs profit. Postal code stays text and is not a place name by itself.",
    ),
    SectionRequirement(
        "Discounts",
        ("discount", "sales"),
        (),
        ("profit", "order_id"),
        "Discount bands need discount and sales. Rates are not rescaled. Profit-by-band needs profit.",
    ),
    SectionRequirement(
        "Shipping",
        ("order_date",),
        ("ship_date", "ship_mode"),
        ("order_id",),
        "Ship-mode mix needs ship_mode. Duration needs ship_date, order_date, and one consistent order_id. Ship date is not a delivery date.",
    ),
)


def field_metadata() -> tuple[FieldSpec, ...]:
    """Return the canonical field definitions in schema order."""
    return CANONICAL_FIELDS


def section_requirements() -> tuple[SectionRequirement, ...]:
    """Return the seven dashboard sections and the fields each one uses."""
    return SECTION_REQUIREMENTS


def suggest_column_mapping(columns: list[str] | tuple[str, ...]) -> MappingSuggestion:
    """Suggest canonical fields for uploaded column names.

    Matching ignores case, repeated whitespace, and ``_``, ``-``, or ``/``
    separators. A column is not accepted when it matches several fields or when
    several columns match the same field.

    Args:
        columns: Header names from an uploaded file.

    Returns:
        Accepted matches, matches that need confirmation, and unmatched columns.
    """
    accepted_pairs: list[tuple[str, str]] = []
    ambiguous: list[AmbiguousMapping] = []
    unmapped: list[str] = []
    for column in columns:
        fields = _matching_fields(column)
        if len(fields) == 1:
            accepted_pairs.append((column, fields[0]))
        elif len(fields) > 1:
            ambiguous.append(
                AmbiguousMapping(
                    (column,),
                    fields,
                    (
                        f"'{column}' matches {' and '.join(fields)}. "
                        "Confirm the intended field before mapping it."
                    ),
                )
            )
        else:
            unmapped.append(column)

    grouped: dict[str, list[str]] = defaultdict(list)
    for source, field in accepted_pairs:
        grouped[field].append(source)
    accepted: list[ColumnMapping] = []
    for field, sources in grouped.items():
        if len(sources) == 1:
            accepted.append(ColumnMapping(sources[0], field))
            continue
        quoted = ", ".join(f"'{source}'" for source in sources)
        ambiguous.append(
            AmbiguousMapping(
                tuple(sources),
                (field,),
                (
                    f"{quoted} all match {field}. "
                    "Confirm which column to use. None were mapped automatically."
                ),
            )
        )
    return MappingSuggestion(tuple(accepted), tuple(ambiguous), tuple(unmapped))


def validate_mapping(
    mapping: Mapping[str, str],
    columns: list[str] | tuple[str, ...],
) -> tuple[ValidationMessage, ...]:
    """Validate a user-confirmed column mapping.

    Args:
        mapping: Uploaded column name to canonical field name.
        columns: Headers available in the upload.

    Returns:
        Error messages for missing fields, unknown names, and duplicate targets.
    """
    messages: list[ValidationMessage] = []
    available = set(columns)
    targets: dict[str, list[str]] = defaultdict(list)
    for source, field in mapping.items():
        if source not in available:
            messages.append(
                ValidationMessage(
                    "error",
                    "missing_source_column",
                    field,
                    f"Mapped column '{source}' is not in the uploaded file.",
                )
            )
        if field not in _FIELDS_BY_NAME:
            messages.append(
                ValidationMessage(
                    "error",
                    "unknown_field",
                    field,
                    f"'{field}' is not a canonical field.",
                )
            )
            continue
        targets[field].append(source)
    for field, sources in targets.items():
        if len(sources) > 1:
            quoted = ", ".join(f"'{source}'" for source in sources)
            messages.append(
                ValidationMessage(
                    "error",
                    "duplicate_mapping",
                    field,
                    f"{field} is mapped from more than one column: {quoted}. Choose one.",
                )
            )
    for field in REQUIRED_FIELDS:
        if field not in targets:
            messages.append(
                ValidationMessage(
                    "error",
                    "missing_required_field",
                    field,
                    f"{field} is required for sales analysis and is not mapped.",
                )
            )
    return tuple(messages)


def validate_assignment_pairs(
    pairs: Sequence[tuple[str, str]],
    columns: list[str] | tuple[str, ...],
) -> tuple[ValidationMessage, ...]:
    """Validate source-to-field pairs, including one source sent to two fields.

    A mapping dictionary cannot represent that conflict. Callers that still
    hold the pairs use this check. Rows are not inspected or removed.

    Args:
        pairs: Source column and canonical field, in the order the caller confirmed them.
        columns: Headers available in the upload.

    Returns:
        Blocking mapping errors.
    """
    messages: list[ValidationMessage] = []
    by_source: dict[str, list[str]] = defaultdict(list)
    for source, field in pairs:
        by_source[source].append(field)
    usable: dict[str, str] = {}
    for source, fields in by_source.items():
        distinct = tuple(dict.fromkeys(fields))
        if len(distinct) > 1:
            quoted = ", ".join(distinct)
            messages.append(
                ValidationMessage(
                    "error",
                    "source_multiple_fields",
                    None,
                    f"'{source}' is mapped to more than one field: {quoted}. Choose one.",
                )
            )
            continue
        usable[source] = distinct[0]
    messages.extend(validate_mapping(usable, columns))
    return tuple(messages)


def mapping_feedback(
    columns: list[str] | tuple[str, ...],
    mapping: Mapping[str, str],
) -> tuple[ValidationMessage, ...]:
    """Describe mapping warnings and notices without reading cell values.

    Blocking errors stay in ``validate_mapping``. Ambiguous headers and
    competing source columns are warnings. Missing conditional fields,
    missing optional fields, and unmatched source columns are notices.
    Nothing is deleted or filled in.

    Args:
        columns: Headers available in the upload.
        mapping: Confirmed source column to canonical field.

    Returns:
        Warning and informational messages.
    """
    messages: list[ValidationMessage] = []
    suggestion = suggest_column_mapping(columns)
    mapped_sources = set(mapping)
    for item in suggestion.ambiguous:
        unused = tuple(source for source in item.source_columns if source not in mapped_sources)
        if not unused:
            continue
        if len(unused) == len(item.source_columns):
            text = item.message
        else:
            quoted = ", ".join(f"'{source}'" for source in unused)
            text = f"{quoted} remained unmapped. {item.message}"
        field = item.canonical_fields[0] if len(item.canonical_fields) == 1 else None
        messages.append(ValidationMessage("warning", "ambiguous_left_unmapped", field, text))

    mapped_fields = set(mapping.values())
    conditional_missing = [name for name in CONDITIONAL_FIELDS if name not in mapped_fields]
    if conditional_missing:
        messages.append(
            ValidationMessage(
                "info",
                "conditional_unmapped",
                None,
                (
                    "Conditional fields without a column: "
                    + ", ".join(conditional_missing)
                    + ". Order counts and average order value need order_id. "
                    "Profit and margin need a recorded profit column. "
                    "Profit is not calculated from cost."
                ),
            )
        )
    optional_missing = [
        field.name
        for field in CANONICAL_FIELDS
        if field.role is FieldRole.OPTIONAL and field.name not in mapped_fields
    ]
    if optional_missing:
        messages.append(
            ValidationMessage(
                "info",
                "optional_unmapped",
                None,
                (
                    "Optional fields without a column: "
                    + ", ".join(optional_missing)
                    + ". Dashboard sections that depend on them stay limited to the mapped fields."
                ),
            )
        )
    unknown = [column for column in suggestion.unmapped if column not in mapped_sources]
    if unknown:
        quoted = ", ".join(f"'{column}'" for column in unknown)
        messages.append(
            ValidationMessage(
                "info",
                "unknown_columns",
                None,
                (
                    f"Columns left unmapped: {quoted}. "
                    "They stay in the upload and are not copied into the canonical table."
                ),
            )
        )
    return tuple(messages)


def validate_upload(
    frame: pd.DataFrame,
    mapping: Mapping[str, str],
    *,
    date_format: str | None = None,
) -> SchemaValidation:
    """Validate an upload and project a canonical copy when the mapping is usable.

    The input frame is not modified. Rows with invalid or missing values are
    retained. Profit is not derived from sales or cost.

    Args:
        frame: Uploaded table.
        mapping: Confirmed source column to canonical field mapping.
        date_format: Explicit ``strptime`` format. When omitted, only ISO dates
            and unambiguous calendar dates are accepted.

    Returns:
        Messages and, when the mapping itself is valid, a canonical copy.
    """
    mapping_messages = validate_mapping(mapping, list(frame.columns))
    if mapping_messages:
        LOGGER.info("Upload mapping has %s message(s).", len(mapping_messages))
        return SchemaValidation(mapping_messages, None)
    canonical = project_canonical(frame, mapping, date_format=date_format)
    value_messages = _validate_values(frame, canonical, mapping, date_format)
    if value_messages:
        LOGGER.info("Upload values have %s message(s).", len(value_messages))
    return SchemaValidation(value_messages, canonical)


def project_canonical(
    frame: pd.DataFrame,
    mapping: Mapping[str, str],
    *,
    date_format: str | None = None,
) -> pd.DataFrame:
    """Copy mapped columns into a new canonical frame.

    Args:
        frame: Uploaded table. It is not changed.
        mapping: Source column to canonical field.
        date_format: Optional explicit date format.

    Returns:
        A new dataframe containing only canonical fields, with the same index.
    """
    projected = pd.DataFrame(index=frame.index)
    for source, field_name in mapping.items():
        field = _FIELDS_BY_NAME[field_name]
        source_values = frame[source]
        if field.name in IDENTIFIER_FIELDS or field.data_type is FieldType.STRING:
            projected[field.name] = _as_text(source_values)
        elif field.data_type is FieldType.DATE:
            projected[field.name] = _parse_dates(source_values, date_format)
        else:
            projected[field.name] = _parse_decimals(source_values)
    return projected


def _matching_fields(column: str) -> tuple[str, ...]:
    key = _normalize(column)
    if key in AMBIGUOUS_NAMES:
        return AMBIGUOUS_NAMES[key]
    matches = [
        field.name
        for field in CANONICAL_FIELDS
        if key in {_normalize(field.name), *(_normalize(alias) for alias in field.aliases)}
    ]
    return tuple(matches)


def _normalize(name: str) -> str:
    text = name.strip().casefold()
    text = re.sub(r"[\s_\-/]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _as_text(values: pd.Series) -> pd.Series:
    def convert(value: object) -> object:
        if _is_blank(value):
            return pd.NA
        if isinstance(value, str):
            return value.strip()
        if isinstance(value, float) and value.is_integer():
            return str(int(value))
        return str(value).strip()

    return values.map(convert).astype("string")


def _parse_dates(values: pd.Series, date_format: str | None) -> pd.Series:
    parsed = [
        _parse_date(value, date_format)[0]
        for value in values.tolist()
    ]
    return pd.Series(parsed, index=values.index, dtype="datetime64[ns]")


def _parse_decimals(values: pd.Series) -> pd.Series:
    parsed = [_parse_decimal(value)[0] for value in values.tolist()]
    return pd.Series(parsed, index=values.index, dtype="Float64")


def _validate_values(
    original: pd.DataFrame,
    canonical: pd.DataFrame,
    mapping: Mapping[str, str],
    date_format: str | None,
) -> tuple[ValidationMessage, ...]:
    messages: list[ValidationMessage] = []
    source_for_field = {field: source for source, field in mapping.items()}
    for field_name, source in source_for_field.items():
        field = _FIELDS_BY_NAME[field_name]
        if field.data_type is FieldType.DATE:
            messages.extend(_date_messages(original[source], field, date_format))
        elif field.data_type is FieldType.DECIMAL:
            messages.extend(_decimal_messages(original[source], field))
        elif field.required:
            messages.extend(_missing_messages(original[source], field))
    if len(canonical) != len(original):
        messages.append(
            ValidationMessage(
                "error",
                "rows_removed",
                None,
                "Validation removed uploaded rows. This schema version must keep every row.",
            )
        )
    return tuple(messages)


def _date_messages(
    values: pd.Series,
    field: FieldSpec,
    date_format: str | None,
) -> list[ValidationMessage]:
    missing_rows: list[str] = []
    invalid: list[tuple[str, str, str]] = []
    for index, value in values.items():
        if _is_blank(value):
            missing_rows.append(str(index))
            continue
        _parsed, problem = _parse_date(value, date_format)
        if problem:
            invalid.append((str(index), _display(value), problem))
    messages: list[ValidationMessage] = []
    if field.required and missing_rows:
        messages.append(_missing_summary(field, missing_rows))
    messages.extend(_invalid_summary(field, "invalid_date", invalid))
    return messages


def _decimal_messages(values: pd.Series, field: FieldSpec) -> list[ValidationMessage]:
    missing_rows: list[str] = []
    invalid: list[tuple[str, str, str]] = []
    for index, value in values.items():
        if _is_blank(value):
            missing_rows.append(str(index))
            continue
        _parsed, problem = _parse_decimal(value)
        if problem:
            invalid.append((str(index), _display(value), problem))
    messages: list[ValidationMessage] = []
    if field.required and missing_rows:
        messages.append(_missing_summary(field, missing_rows))
    messages.extend(_invalid_summary(field, "invalid_number", invalid))
    return messages


def _missing_messages(values: pd.Series, field: FieldSpec) -> list[ValidationMessage]:
    missing_rows = [str(index) for index, value in values.items() if _is_blank(value)]
    if not missing_rows:
        return []
    return [_missing_summary(field, missing_rows)]


def _missing_summary(field: FieldSpec, rows: list[str]) -> ValidationMessage:
    preview = ", ".join(rows[:DETAIL_LIMIT])
    extra = f" and {len(rows) - DETAIL_LIMIT} more" if len(rows) > DETAIL_LIMIT else ""
    return ValidationMessage(
        "error",
        "missing_required_value",
        field.name,
        (
            f"{field.name} is required and is missing in {len(rows)} row(s) "
            f"(indexes {preview}{extra}). Those rows were not removed."
        ),
    )


def _invalid_summary(
    field: FieldSpec,
    code: str,
    problems: list[tuple[str, str, str]],
) -> list[ValidationMessage]:
    if not problems:
        return []
    shown = problems[:DETAIL_LIMIT]
    details = "; ".join(
        f"index {index} value {value!r} {problem}" for index, value, problem in shown
    )
    extra = ""
    if len(problems) > DETAIL_LIMIT:
        extra = f" {len(problems) - DETAIL_LIMIT} additional values were also invalid."
    return [
        ValidationMessage(
            "error",
            code,
            field.name,
            (
                f"{field.name} has {len(problems)} invalid value(s). {details}.{extra} "
                "Those rows were not removed."
            ),
        )
    ]


def _parse_date(
    value: object,
    date_format: str | None,
) -> tuple[pd.Timestamp, str | None]:
    if _is_blank(value):
        return pd.NaT, None
    if isinstance(value, pd.Timestamp):
        return value, None
    if isinstance(value, datetime):
        return pd.Timestamp(value), None
    if isinstance(value, date):
        return pd.Timestamp(value), None
    text = str(value).strip()
    if date_format:
        parsed = pd.to_datetime(text, format=date_format, errors="coerce")
        if pd.isna(parsed):
            return pd.NaT, f"does not match {date_format}"
        return pd.Timestamp(parsed), None
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
        parsed = pd.to_datetime(text, format="%Y-%m-%d", errors="coerce")
        if pd.isna(parsed):
            return pd.NaT, "is not a valid ISO date"
        return pd.Timestamp(parsed), None
    month_first = pd.to_datetime(text, format="%m/%d/%Y", errors="coerce")
    day_first = pd.to_datetime(text, format="%d/%m/%Y", errors="coerce")
    month_ok = not pd.isna(month_first)
    day_ok = not pd.isna(day_first)
    if month_ok and day_ok and pd.Timestamp(month_first) != pd.Timestamp(day_first):
        return pd.NaT, "is an ambiguous calendar date; choose a date format"
    if month_ok:
        return pd.Timestamp(month_first), None
    if day_ok:
        return pd.Timestamp(day_first), None
    return pd.NaT, "is not a recognized date"


def _parse_decimal(value: object) -> tuple[float | None, str | None]:
    if _is_blank(value):
        return None, None
    if isinstance(value, bool):
        return None, "is not a number"
    if isinstance(value, (int, float)):
        if isinstance(value, float) and math.isnan(value):
            return None, None
        return float(value), None
    text = str(value).strip().replace(",", "")
    if text.endswith("%"):
        return None, "is not a plain number"
    try:
        return float(Decimal(text)), None
    except InvalidOperation:
        return None, "is not a number"


def _is_blank(value: object) -> bool:
    if value is None or value is pd.NA:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    try:
        if pd.isna(value):
            return True
    except TypeError:
        return False
    return isinstance(value, str) and value.strip() == ""


def _display(value: object) -> str:
    return str(value).strip()
