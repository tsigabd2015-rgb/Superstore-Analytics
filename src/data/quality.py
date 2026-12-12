"""Row-level quality checks for a mapped retail upload.

The original frame is read and left unchanged. Questionable rows stay in the
returned canonical copy. Missing profit stays missing, and profit is never
calculated from cost. Negative recorded profit is a loss, not a defect.

Blocking errors prevent publication. Warnings stay with the dataset until a
later upload screen records explicit acceptance. Informational notices do not
prevent publication.
"""

from __future__ import annotations

import csv
import math
import re
from collections import Counter
from dataclasses import dataclass, replace
from io import StringIO
from typing import Mapping

import pandas as pd

from src.data.schema import (
    _is_blank,
    _parse_date,
    _parse_decimal,
    project_canonical,
    validate_mapping,
)

STATUS_READY = "ready"
STATUS_REVIEW = "review"
STATUS_BLOCKED = "blocked"


class Severity:
    """Stable severity labels for a later validation screen."""

    ERROR = "ERROR"
    WARNING = "WARNING"
    INFO = "INFO"


@dataclass(frozen=True)
class Rule:
    """One quality rule and the action a person should take."""

    rule_id: str
    severity: str
    action: str


RULES: tuple[Rule, ...] = (
    Rule("missing_required_column", Severity.ERROR, "Map the required column, then validate again."),
    Rule("duplicate_mapping", Severity.ERROR, "Choose one source column for this field."),
    Rule("unknown_field", Severity.ERROR, "Choose a canonical field from the schema."),
    Rule("missing_source_column", Severity.ERROR, "Map a column that exists in the uploaded file."),
    Rule("source_multiple_fields", Severity.ERROR, "Map this source column to one canonical field."),
    Rule("missing_order_date", Severity.ERROR, "Enter an order date or remove the line from the source file."),
    Rule("invalid_order_date", Severity.ERROR, "Correct the order date. The row was kept."),
    Rule("ambiguous_order_date", Severity.ERROR, "Choose MM/DD/YYYY, DD/MM/YYYY, or YYYY-MM-DD. The date was not guessed."),
    Rule("missing_sales", Severity.ERROR, "Enter a sales amount. The row was kept and sales was not invented."),
    Rule("invalid_sales", Severity.ERROR, "Enter a plain sales number. The row was kept."),
    Rule("nonfinite_sales", Severity.ERROR, "Replace the infinite sales value. The row was kept."),
    Rule("negative_sales", Severity.WARNING, "Review the negative sales amount. It was kept and not treated as invalid automatically."),
    Rule("zero_sales", Severity.INFO, "No action is required. A zero sales amount can be legitimate."),
    Rule("negative_quantity", Severity.WARNING, "Review the negative quantity. The row was kept."),
    Rule("zero_quantity", Severity.WARNING, "Review the zero quantity. The row was kept."),
    Rule("invalid_quantity", Severity.WARNING, "Correct the quantity or leave it blank. The row was kept."),
    Rule("nonfinite_quantity", Severity.WARNING, "Replace the infinite quantity. The row was kept."),
    Rule("invalid_discount", Severity.WARNING, "Correct the discount. It was not treated as zero and the row was kept."),
    Rule("negative_discount", Severity.WARNING, "Review the negative discount. It was not treated as zero."),
    Rule("discount_above_one", Severity.INFO, "Confirm the discount scale. Values above 1 are kept and are not divided by 100."),
    Rule("missing_profit", Severity.INFO, "Leave the profit missing. It is not calculated from cost."),
    Rule("profit_not_recorded", Severity.INFO, "Map a profit column when profit was recorded. It is not calculated from cost."),
    Rule("invalid_profit", Severity.WARNING, "Correct the profit text or leave it blank. The value was not replaced."),
    Rule("nonfinite_profit", Severity.WARNING, "Replace the infinite profit. The recorded loss amounts were left unchanged."),
    Rule("duplicate_line", Severity.WARNING, "Review the identical rows. They were kept because a repeated line can be legitimate."),
    Rule("repeated_order_id", Severity.INFO, "No action is required. Several lines may share one order ID."),
    Rule("inconsistent_order_date", Severity.WARNING, "Review the order dates on this order. The lines were kept."),
    Rule("inconsistent_customer_id", Severity.WARNING, "Review the customer IDs on this order. The lines were kept."),
    Rule("inconsistent_ship_date", Severity.WARNING, "Review the ship dates on this order. A ship date is not a delivery date."),
    Rule("inconsistent_ship_mode", Severity.WARNING, "Review the ship modes on this order. The lines were kept."),
    Rule("missing_customer_id", Severity.WARNING, "Add a customer ID to include the line in customer rankings."),
    Rule("missing_product_id", Severity.WARNING, "Add a product ID where the source file should identify the product."),
    Rule("missing_product_name", Severity.WARNING, "Add a product name where the source file should name the product."),
    Rule("missing_ship_date", Severity.INFO, "No action is required. Shipping duration is omitted when the ship date is blank."),
    Rule("invalid_ship_date", Severity.WARNING, "Correct the ship date. It was not interpreted as a delivery date."),
    Rule("ambiguous_ship_date", Severity.WARNING, "Choose an explicit date format. The ship date was not guessed."),
    Rule("ship_before_order", Severity.WARNING, "Review the ship date. It is earlier than the order date and is not a delivery date."),
)
_RULES = {rule.rule_id: rule for rule in RULES}

_MAPPING_RULES = {
    "missing_required_field": "missing_required_column",
    "duplicate_mapping": "duplicate_mapping",
    "unknown_field": "unknown_field",
    "missing_source_column": "missing_source_column",
    "source_multiple_fields": "source_multiple_fields",
}
_CONSISTENCY_FIELDS = (
    ("order_date", "inconsistent_order_date", "order date"),
    ("customer_id", "inconsistent_customer_id", "customer ID"),
    ("ship_date", "inconsistent_ship_date", "ship date"),
    ("ship_mode", "inconsistent_ship_mode", "ship mode"),
)
_VALUE_LIMIT = 200
_FORMULA_STARTS = frozenset("=+-@")
_PLAIN_NEGATIVE_NUMBER = re.compile(r"-\d+(?:\.\d+)?(?:[eE][+-]?\d+)?\Z")


@dataclass(frozen=True)
class RowIssue:
    """One quality finding. ``row_position`` is the 0-based input position."""

    rule_id: str
    severity: str
    row_position: int | None
    source_index: str | None
    order_id: str | None
    field: str | None
    original_value: str | None
    explanation: str
    action: str


@dataclass(frozen=True)
class RetailValidation:
    """Quality result for one mapped upload. The input frame is not included."""

    status: str
    input_row_count: int
    valid_row_count: int
    warning_row_count: int
    error_row_count: int
    issue_counts: tuple[tuple[str, int], ...]
    issues: tuple[RowIssue, ...]
    canonical_frame: pd.DataFrame | None
    warnings_accepted: bool = False

    @property
    def publishable(self) -> bool:
        """Return whether the dataset may be published with the current acceptance."""
        if self.status == STATUS_BLOCKED:
            return False
        if self.status == STATUS_REVIEW and not self.warnings_accepted:
            return False
        return True

    def with_warning_acceptance(self, accepted: bool = True) -> RetailValidation:
        """Record a later screen's explicit acceptance of warnings.

        Acceptance does not remove issues and cannot publish a dataset that
        still has a blocking error.
        """
        if not accepted or self.status == STATUS_BLOCKED or self.warning_row_count == 0:
            return self
        return replace(self, warnings_accepted=True, status=STATUS_READY)


@dataclass(frozen=True)
class ValidationReportExport:
    """CSV text for a later download. Nothing is written to disk."""

    issues_csv: str
    summary_csv: str


def quality_rules() -> tuple[Rule, ...]:
    """Return the stable rule catalog."""
    return RULES


def validate_retail_quality(
    frame: pd.DataFrame,
    mapping: Mapping[str, str],
    *,
    date_format: str | None = None,
) -> RetailValidation:
    """Check one mapped upload and return a separate canonical copy.

    Args:
        frame: Uploaded table. It is not modified.
        mapping: Confirmed source column to canonical field.
        date_format: Explicit ``strptime`` format. Ambiguous dates are not guessed
            when this is omitted.

    Returns:
        Structured issues and a canonical copy that still contains every row.
    """
    mapping_issues = _mapping_issues(validate_mapping(mapping, list(frame.columns)))
    if mapping_issues:
        return _assemble(frame, mapping_issues, None)
    canonical = project_canonical(frame, mapping, date_format=date_format)
    issues = _row_issues(frame, canonical, mapping, date_format)
    return _assemble(frame, issues, canonical)


def export_validation_report(result: RetailValidation) -> ValidationReportExport:
    """Build CSV text for the issue list and the validation summary.

    ``row_position`` stays 0-based. The upload screen shows that position plus
    one. Text that a spreadsheet could treat as a formula is prefixed with one
    apostrophe. The original characters remain, and a plain negative number is
    left unchanged. The source table is not part of this export.
    """
    return ValidationReportExport(issues_csv=_issues_csv(result), summary_csv=_summary_csv(result))


def _neutralise_spreadsheet_text(value: str | None) -> str:
    """Stop a CSV cell from being opened as a spreadsheet formula.

    Quoting the field is not enough. Excel still evaluates a quoted cell that
    begins with ``=``, ``+``, ``-``, or ``@``. One apostrophe is added at the
    front and every original character stays after it. Leading whitespace and
    characters with code points below 32 are ignored for that decision and
    remain in the cell. A value whose significant text is only a negative
    number is unchanged, so recorded negative sales and profit stay numeric.
    """
    if value is None:
        return ""
    index = 0
    while index < len(value) and (value[index].isspace() or ord(value[index]) < 32):
        index += 1
    significant = value[index:].strip()
    if not significant or significant[0] not in _FORMULA_STARTS:
        return value
    if _PLAIN_NEGATIVE_NUMBER.fullmatch(significant):
        return value
    return "'" + value


def _mapping_issues(messages: tuple[object, ...]) -> list[RowIssue]:
    issues: list[RowIssue] = []
    for message in messages:
        rule_id = _MAPPING_RULES.get(message.code, message.code)
        rule = _RULES.get(rule_id)
        severity = rule.severity if rule is not None else Severity.ERROR
        action = rule.action if rule is not None else "Correct the column mapping and validate again."
        issues.append(
            RowIssue(
                rule_id,
                severity,
                None,
                None,
                None,
                message.field,
                None,
                message.message,
                action,
            )
        )
    return issues


def _row_issues(
    frame: pd.DataFrame,
    canonical: pd.DataFrame,
    mapping: Mapping[str, str],
    date_format: str | None,
) -> list[RowIssue]:
    source_for = {field: source for source, field in mapping.items()}
    issues: list[RowIssue] = []
    order_ids = _order_ids(canonical)
    for position, label in enumerate(frame.index):
        order_id = order_ids[position]
        _append_dates(issues, frame, source_for, date_format, position, label, order_id)
        _append_sales(issues, frame, source_for, position, label, order_id)
        _append_quantity(issues, frame, source_for, position, label, order_id)
        _append_discount(issues, frame, source_for, position, label, order_id)
        _append_profit(issues, frame, source_for, position, label, order_id)
        _append_identifiers(issues, frame, source_for, position, label, order_id)
    if "profit" not in source_for:
        issues.append(
            _make(
                "profit_not_recorded",
                None,
                None,
                None,
                "profit",
                None,
                "Profit is not in the mapping. It stays unrecorded and is not calculated from cost.",
            )
        )
    # Compare the canonical fields that publication will keep. Unmapped source
    # columns stay on the original frame and do not decide this warning.
    issues.extend(_duplicate_issues(canonical, order_ids))
    issues.extend(_consistency_issues(frame, canonical, source_for, order_ids))
    issues.extend(_ship_before_order_issues(frame, canonical, source_for, order_ids))
    repeated = _repeated_order_count(order_ids)
    if repeated:
        issues.append(
            _make(
                "repeated_order_id",
                None,
                None,
                None,
                "order_id",
                None,
                (
                    f"{repeated} order IDs appear on more than one line. "
                    "Repeated order IDs are normal for an order with several product lines "
                    "and were not treated as duplicate records."
                ),
            )
        )
    return issues


def _append_dates(
    issues: list[RowIssue],
    frame: pd.DataFrame,
    source_for: Mapping[str, str],
    date_format: str | None,
    position: int,
    label: object,
    order_id: str | None,
) -> None:
    if "order_date" in source_for:
        _append_date(
            issues,
            frame.at[label, source_for["order_date"]],
            date_format,
            position,
            label,
            order_id,
            field="order_date",
            missing_rule="missing_order_date",
            invalid_rule="invalid_order_date",
            ambiguous_rule="ambiguous_order_date",
            missing_text="Order date is blank. The row was kept.",
        )
    if "ship_date" in source_for:
        _append_date(
            issues,
            frame.at[label, source_for["ship_date"]],
            date_format,
            position,
            label,
            order_id,
            field="ship_date",
            missing_rule="missing_ship_date",
            invalid_rule="invalid_ship_date",
            ambiguous_rule="ambiguous_ship_date",
            missing_text="Ship date is blank. Duration is omitted for this line, and no delivery date was inferred.",
        )


def _append_date(
    issues: list[RowIssue],
    value: object,
    date_format: str | None,
    position: int,
    label: object,
    order_id: str | None,
    *,
    field: str,
    missing_rule: str,
    invalid_rule: str,
    ambiguous_rule: str,
    missing_text: str,
) -> None:
    if _is_blank(value):
        issues.append(_make(missing_rule, position, label, order_id, field, None, missing_text))
        return
    _parsed, problem = _parse_date(value, date_format)
    if problem is None:
        return
    rule_id = ambiguous_rule if "ambiguous" in problem else invalid_rule
    shown = _original_text(value)
    issues.append(
        _make(
            rule_id,
            position,
            label,
            order_id,
            field,
            shown,
            f"{field} value {shown!r} {problem}. The original text was kept.",
        )
    )


def _append_sales(
    issues: list[RowIssue],
    frame: pd.DataFrame,
    source_for: Mapping[str, str],
    position: int,
    label: object,
    order_id: str | None,
) -> None:
    source = source_for.get("sales")
    if source is None:
        return
    value = frame.at[label, source]
    parsed, problem = _number(value)
    shown = _original_text(value)
    if _is_blank(value):
        issues.append(_make("missing_sales", position, label, order_id, "sales", None, "Sales is blank. The row was kept."))
        return
    if problem is not None:
        issues.append(
            _make(
                "invalid_sales",
                position,
                label,
                order_id,
                "sales",
                shown,
                f"Sales value {shown!r} {problem}. The row was kept.",
            )
        )
        return
    if parsed is not None and not math.isfinite(parsed):
        issues.append(
            _make(
                "nonfinite_sales",
                position,
                label,
                order_id,
                "sales",
                shown,
                f"Sales value {shown!r} is not a finite number. The row was kept.",
            )
        )
        return
    if parsed is not None and parsed < 0:
        issues.append(
            _make(
                "negative_sales",
                position,
                label,
                order_id,
                "sales",
                shown,
                f"Sales is {shown}. Negative sales is reported for review and was not deleted.",
            )
        )
    elif parsed == 0:
        issues.append(
            _make(
                "zero_sales",
                position,
                label,
                order_id,
                "sales",
                shown,
                "Sales is zero. The row remains publishable without treating zero as an error.",
            )
        )


def _append_quantity(
    issues: list[RowIssue],
    frame: pd.DataFrame,
    source_for: Mapping[str, str],
    position: int,
    label: object,
    order_id: str | None,
) -> None:
    parsed, problem, shown = _optional_number(frame, source_for, label, "quantity")
    if parsed is None and problem is None and shown is None:
        return
    if problem is not None:
        issues.append(
            _make(
                "invalid_quantity",
                position,
                label,
                order_id,
                "quantity",
                shown,
                f"Quantity value {shown!r} {problem}. The row was kept.",
            )
        )
        return
    if parsed is not None and not math.isfinite(parsed):
        issues.append(
            _make(
                "nonfinite_quantity",
                position,
                label,
                order_id,
                "quantity",
                shown,
                f"Quantity value {shown!r} is not a finite number. The row was kept.",
            )
        )
        return
    if parsed is not None and parsed < 0:
        issues.append(
            _make(
                "negative_quantity",
                position,
                label,
                order_id,
                "quantity",
                shown,
                f"Quantity is {shown}. The row was kept for review.",
            )
        )
    elif parsed == 0:
        issues.append(
            _make(
                "zero_quantity",
                position,
                label,
                order_id,
                "quantity",
                shown,
                "Quantity is zero. The row was kept for review.",
            )
        )


def _append_discount(
    issues: list[RowIssue],
    frame: pd.DataFrame,
    source_for: Mapping[str, str],
    position: int,
    label: object,
    order_id: str | None,
) -> None:
    parsed, problem, shown = _optional_number(frame, source_for, label, "discount")
    if parsed is None and problem is None and shown is None:
        return
    if problem is not None or (parsed is not None and not math.isfinite(parsed)):
        detail = problem or "is not a finite number"
        issues.append(
            _make(
                "invalid_discount",
                position,
                label,
                order_id,
                "discount",
                shown,
                f"Discount value {shown!r} {detail}. It was not treated as zero.",
            )
        )
        return
    if parsed is not None and parsed < 0:
        issues.append(
            _make(
                "negative_discount",
                position,
                label,
                order_id,
                "discount",
                shown,
                f"Discount is {shown}. A negative discount was kept for review and was not treated as zero.",
            )
        )
    elif parsed is not None and parsed > 1:
        issues.append(
            _make(
                "discount_above_one",
                position,
                label,
                order_id,
                "discount",
                shown,
                f"Discount is {shown}, which is above 1. The value was kept and was not rescaled.",
            )
        )


def _append_profit(
    issues: list[RowIssue],
    frame: pd.DataFrame,
    source_for: Mapping[str, str],
    position: int,
    label: object,
    order_id: str | None,
) -> None:
    source = source_for.get("profit")
    if source is None:
        return
    value = frame.at[label, source]
    if _is_blank(value):
        issues.append(
            _make(
                "missing_profit",
                position,
                label,
                order_id,
                "profit",
                None,
                "Profit is blank. It stays missing and is not calculated from cost.",
            )
        )
        return
    parsed, problem = _number(value)
    shown = _original_text(value)
    if problem is not None:
        issues.append(
            _make(
                "invalid_profit",
                position,
                label,
                order_id,
                "profit",
                shown,
                f"Profit value {shown!r} {problem}. The blank was not filled from cost.",
            )
        )
        return
    if parsed is not None and not math.isfinite(parsed):
        issues.append(
            _make(
                "nonfinite_profit",
                position,
                label,
                order_id,
                "profit",
                shown,
                f"Profit value {shown!r} is not a finite number. The row was kept.",
            )
        )


def _append_identifiers(
    issues: list[RowIssue],
    frame: pd.DataFrame,
    source_for: Mapping[str, str],
    position: int,
    label: object,
    order_id: str | None,
) -> None:
    checks = (
        ("customer_id", "missing_customer_id", "Customer ID is blank. The line stays in sales totals and is omitted from customer rankings."),
        ("product_id", "missing_product_id", "Product ID is blank. The row was kept."),
        ("product_name", "missing_product_name", "Product name is blank. The row was kept."),
    )
    for field, rule_id, explanation in checks:
        source = source_for.get(field)
        if source is None or not _is_blank(frame.at[label, source]):
            continue
        issues.append(_make(rule_id, position, label, order_id, field, None, explanation))


def _duplicate_issues(frame: pd.DataFrame, order_ids: list[str | None]) -> list[RowIssue]:
    if frame.empty:
        return []
    mask = frame.duplicated(keep=False)
    issues: list[RowIssue] = []
    for position, label in enumerate(frame.index):
        if not bool(mask.iloc[position]):
            continue
        issues.append(
            _make(
                "duplicate_line",
                position,
                label,
                order_ids[position],
                None,
                None,
                "The canonical fields on this row match another row. The row was kept. An identical line can be legitimate.",
            )
        )
    return issues


def _consistency_issues(
    frame: pd.DataFrame,
    canonical: pd.DataFrame,
    source_for: Mapping[str, str],
    order_ids: list[str | None],
) -> list[RowIssue]:
    if "order_id" not in canonical.columns or canonical.empty:
        return []
    issues: list[RowIssue] = []
    present = [(field, rule_id, label) for field, rule_id, label in _CONSISTENCY_FIELDS if field in canonical.columns]
    grouped = canonical.groupby("order_id", dropna=True, sort=False)
    for field, rule_id, label in present:
        counts = grouped[field].nunique(dropna=False)
        conflict_ids = {str(order_id) for order_id, count in counts.items() if int(count) > 1}
        if not conflict_ids:
            continue
        for position, index in enumerate(frame.index):
            order_id = order_ids[position]
            if order_id not in conflict_ids:
                continue
            source_name = source_for.get(field)
            raw_value = frame.at[index, source_name] if source_name is not None else canonical.at[index, field]
            shown = _original_text(raw_value)
            issues.append(
                _make(
                    rule_id,
                    position,
                    index,
                    order_id,
                    field,
                    shown,
                    (
                        f"Order {order_id} has more than one {label}. "
                        "The lines were kept and need review. This is not automatically an error."
                    ),
                )
            )
    return issues


def _ship_before_order_issues(
    frame: pd.DataFrame,
    canonical: pd.DataFrame,
    source_for: Mapping[str, str],
    order_ids: list[str | None],
) -> list[RowIssue]:
    if "order_date" not in canonical.columns or "ship_date" not in canonical.columns:
        return []
    source = source_for.get("ship_date")
    issues: list[RowIssue] = []
    for position, label in enumerate(frame.index):
        order_date = canonical.at[label, "order_date"]
        ship_date = canonical.at[label, "ship_date"]
        if pd.isna(order_date) or pd.isna(ship_date):
            continue
        if pd.Timestamp(ship_date).normalize() < pd.Timestamp(order_date).normalize():
            shown = _original_text(frame.at[label, source]) if source is not None else _original_text(ship_date)
            issues.append(
                _make(
                    "ship_before_order",
                    position,
                    label,
                    order_ids[position],
                    "ship_date",
                    shown,
                    "The ship date is earlier than the order date. The row was kept. Ship date is not a delivery date.",
                )
            )
    return issues


def _repeated_order_count(order_ids: list[str | None]) -> int:
    counts = Counter(order_id for order_id in order_ids if order_id is not None)
    return sum(1 for count in counts.values() if count > 1)


def _optional_number(
    frame: pd.DataFrame,
    source_for: Mapping[str, str],
    label: object,
    field: str,
) -> tuple[float | None, str | None, str | None]:
    source = source_for.get(field)
    if source is None:
        return None, None, None
    value = frame.at[label, source]
    if _is_blank(value):
        return None, None, None
    parsed, problem = _number(value)
    return parsed, problem, _original_text(value)


def _number(value: object) -> tuple[float | None, str | None]:
    return _parse_decimal(value)


def _order_ids(canonical: pd.DataFrame) -> list[str | None]:
    if "order_id" not in canonical.columns:
        return [None] * len(canonical)
    return [_identifier(value) for value in canonical["order_id"].tolist()]


def _identifier(value: object) -> str | None:
    if _is_blank(value):
        return None
    return str(value).strip()


def _make(
    rule_id: str,
    position: int | None,
    label: object | None,
    order_id: str | None,
    field: str | None,
    original: str | None,
    explanation: str,
) -> RowIssue:
    rule = _RULES[rule_id]
    source_index = None if label is None else str(label)
    return RowIssue(
        rule_id,
        rule.severity,
        position,
        source_index,
        order_id,
        field,
        original,
        explanation,
        rule.action,
    )


def _original_text(value: object) -> str | None:
    if _is_blank(value):
        return None
    text = str(value).strip().replace("\r", " ").replace("\n", " ")
    if len(text) > _VALUE_LIMIT:
        return text[: _VALUE_LIMIT - 3] + "..."
    return text


def _assemble(
    frame: pd.DataFrame,
    issues: list[RowIssue],
    canonical: pd.DataFrame | None,
) -> RetailValidation:
    ordered = tuple(
        sorted(
            issues,
            key=lambda issue: (
                issue.row_position is not None,
                -1 if issue.row_position is None else issue.row_position,
                issue.rule_id,
            ),
        )
    )
    error_positions = {issue.row_position for issue in ordered if issue.severity == Severity.ERROR and issue.row_position is not None}
    warning_positions = {
        issue.row_position
        for issue in ordered
        if issue.severity == Severity.WARNING and issue.row_position is not None and issue.row_position not in error_positions
    }
    dataset_blocked = any(issue.severity == Severity.ERROR and issue.row_position is None for issue in ordered)
    error_row_count = len(error_positions)
    warning_row_count = len(warning_positions)
    if dataset_blocked and canonical is None:
        valid_row_count = 0
    else:
        valid_row_count = len(frame) - error_row_count - warning_row_count
    if dataset_blocked or error_row_count:
        status = STATUS_BLOCKED
    elif warning_row_count:
        status = STATUS_REVIEW
    else:
        status = STATUS_READY
    counts = Counter(issue.rule_id for issue in ordered)
    return RetailValidation(
        status=status,
        input_row_count=len(frame),
        valid_row_count=valid_row_count,
        warning_row_count=warning_row_count,
        error_row_count=error_row_count,
        issue_counts=tuple(sorted(counts.items())),
        issues=ordered,
        canonical_frame=canonical,
    )


def _issues_csv(result: RetailValidation) -> str:
    buffer = StringIO()
    writer = csv.DictWriter(
        buffer,
        fieldnames=(
            "rule_id",
            "severity",
            "row_position",
            "source_index",
            "order_id",
            "field",
            "original_value",
            "explanation",
            "action",
        ),
    )
    writer.writeheader()
    for issue in result.issues:
        writer.writerow(
            {
                "rule_id": issue.rule_id,
                "severity": issue.severity,
                "row_position": "" if issue.row_position is None else issue.row_position,
                "source_index": _neutralise_spreadsheet_text(issue.source_index),
                "order_id": _neutralise_spreadsheet_text(issue.order_id),
                "field": _neutralise_spreadsheet_text(issue.field),
                "original_value": _neutralise_spreadsheet_text(issue.original_value),
                "explanation": _neutralise_spreadsheet_text(issue.explanation),
                "action": _neutralise_spreadsheet_text(issue.action),
            }
        )
    return buffer.getvalue()


def _summary_csv(result: RetailValidation) -> str:
    buffer = StringIO()
    writer = csv.writer(buffer)
    writer.writerow(("section", "key", "value"))
    writer.writerow(("summary", "status", result.status))
    writer.writerow(("summary", "input_rows", result.input_row_count))
    writer.writerow(("summary", "valid_rows", result.valid_row_count))
    writer.writerow(("summary", "warning_rows", result.warning_row_count))
    writer.writerow(("summary", "error_rows", result.error_row_count))
    writer.writerow(("summary", "publishable", "yes" if result.publishable else "no"))
    writer.writerow(("summary", "warnings_accepted", "yes" if result.warnings_accepted else "no"))
    counted = dict(result.issue_counts)
    for rule in RULES:
        if rule.rule_id in counted:
            writer.writerow(("rule", rule.rule_id, counted[rule.rule_id]))
    return buffer.getvalue()
