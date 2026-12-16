"""Row-level retail quality checks. Synthetic frames only, plus the cleaned sample."""

from __future__ import annotations

import csv
import hashlib
from datetime import date
from io import StringIO

import pandas as pd
import pytest

from dashboard.canonical_loader import default_cleaned_path, load_canonical_dataset
from src.analytics.aggregates import summarise_lines
from src.data.file_loader import load_table
from src.data.quality import (
    STATUS_BLOCKED,
    STATUS_READY,
    STATUS_REVIEW,
    RetailValidation,
    RowIssue,
    Severity,
    export_validation_report,
    validate_retail_quality,
)
from tests.optional_sample import optional_cleaned_sample
from src.data.schema import suggest_column_mapping


def _mapping(columns: list[str] | tuple[str, ...]) -> dict[str, str]:
    suggestion = suggest_column_mapping(columns)
    return {item.source_column: item.canonical_field for item in suggestion.accepted}


def _rules(result) -> set[str]:
    return {issue.rule_id for issue in result.issues}


def _one(result, rule_id: str):
    matches = [issue for issue in result.issues if issue.rule_id == rule_id]
    assert matches
    return matches


def test_missing_and_invalid_order_dates_block_publication() -> None:
    frame = pd.DataFrame(
        {"order_date": ["", "yesterday", "02/03/2016"], "sales": ["10", "10", "10"]},
        index=[4, 9, 12],
    )
    before = frame.copy()
    result = validate_retail_quality(frame, _mapping(frame.columns))
    assert result.status == STATUS_BLOCKED
    assert not result.publishable
    assert not result.with_warning_acceptance().publishable
    assert result.input_row_count == 3
    assert result.error_row_count == 3
    assert result.canonical_frame is not None
    assert len(result.canonical_frame) == 3
    assert list(result.canonical_frame.index) == [4, 9, 12]
    missing = _one(result, "missing_order_date")[0]
    assert missing.severity == Severity.ERROR
    assert missing.row_position == 0
    assert missing.source_index == "4"
    assert missing.action
    invalid = _one(result, "invalid_order_date")[0]
    assert invalid.row_position == 1
    assert invalid.original_value == "yesterday"
    ambiguous = _one(result, "ambiguous_order_date")[0]
    assert ambiguous.row_position == 2
    assert "not guessed" in ambiguous.action
    pd.testing.assert_frame_equal(frame, before)


def test_explicit_date_format_parses_without_guessing() -> None:
    frame = pd.DataFrame({"order_date": ["02/03/2016"], "sales": ["5"]})
    before = frame.copy()
    month_first = validate_retail_quality(frame, _mapping(frame.columns), date_format="%m/%d/%Y")
    day_first = validate_retail_quality(frame, _mapping(frame.columns), date_format="%d/%m/%Y")
    iso_mismatch = validate_retail_quality(frame, _mapping(frame.columns), date_format="%Y-%m-%d")
    assert month_first.status == STATUS_READY
    assert str(month_first.canonical_frame.loc[0, "order_date"].date()) == "2016-02-03"
    assert str(day_first.canonical_frame.loc[0, "order_date"].date()) == "2016-03-02"
    assert "invalid_order_date" in _rules(iso_mismatch)
    assert frame.loc[0, "order_date"] == "02/03/2016"
    pd.testing.assert_frame_equal(frame, before)


def test_missing_and_non_numeric_sales_are_blocking_errors() -> None:
    frame = pd.DataFrame({"order_date": ["2016-01-01", "2016-01-02"], "sales": ["", "n/a"]})
    result = validate_retail_quality(frame, _mapping(frame.columns))
    assert result.status == STATUS_BLOCKED
    assert {issue.rule_id for issue in result.issues if issue.row_position == 0} >= {"missing_sales"}
    assert _one(result, "invalid_sales")[0].original_value == "n/a"
    assert result.canonical_frame["sales"].isna().all()


def test_non_finite_sales_quantity_and_profit_are_reported() -> None:
    frame = pd.DataFrame(
        {
            "order_date": ["2016-01-01", "2016-01-02", "2016-01-03"],
            "sales": [float("inf"), "-inf", "10"],
            "quantity": [float("inf"), "1", "2"],
            "profit": ["3", float("nan"), "inf"],
        }
    )
    result = validate_retail_quality(frame, _mapping(frame.columns))
    assert "nonfinite_sales" in _rules(result)
    assert "nonfinite_quantity" in _rules(result)
    assert "nonfinite_profit" in _rules(result)
    assert result.error_row_count == 2
    assert result.canonical_frame.loc[1, "profit"] is pd.NA or pd.isna(result.canonical_frame.loc[1, "profit"])


def test_negative_sales_requires_review_and_zero_sales_can_publish() -> None:
    negative = validate_retail_quality(
        pd.DataFrame({"order_date": ["2016-01-01"], "sales": ["-2.50"]}),
        {"order_date": "order_date", "sales": "sales"},
    )
    assert negative.status == STATUS_REVIEW
    assert not negative.publishable
    accepted = negative.with_warning_acceptance(True)
    assert accepted.publishable
    assert accepted.issues == negative.issues
    assert _one(negative, "negative_sales")[0].severity == Severity.WARNING
    zero = validate_retail_quality(
        pd.DataFrame({"order_date": ["2016-01-01"], "sales": ["0"]}),
        {"order_date": "order_date", "sales": "sales"},
    )
    assert zero.status == STATUS_READY
    assert zero.publishable
    assert _one(zero, "zero_sales")[0].severity == Severity.INFO


def test_negative_and_zero_quantities_are_warnings() -> None:
    frame = pd.DataFrame(
        {
            "order_date": ["2016-01-01", "2016-01-02", "2016-01-03"],
            "sales": ["5", "5", "5"],
            "quantity": ["-1", "0", "n/a"],
        }
    )
    result = validate_retail_quality(frame, _mapping(frame.columns))
    assert result.status == STATUS_REVIEW
    assert _rules(result) >= {"negative_quantity", "zero_quantity", "invalid_quantity"}
    assert result.error_row_count == 0
    assert result.with_warning_acceptance().publishable


def test_discount_problems_keep_the_recorded_scale() -> None:
    frame = pd.DataFrame(
        {
            "order_date": ["2016-01-01", "2016-01-02", "2016-01-03", "2016-01-04", "2016-01-05"],
            "sales": ["5", "5", "5", "5", "5"],
            "discount": ["-0.1", "1.5", "15%", "no", "1"],
        }
    )
    result = validate_retail_quality(frame, _mapping(frame.columns))
    assert _one(result, "negative_discount")[0].severity == Severity.WARNING
    assert _one(result, "discount_above_one")[0].severity == Severity.INFO
    assert len(_one(result, "invalid_discount")) == 2
    assert "discount_above_one" in dict(result.issue_counts)
    assert result.canonical_frame.loc[1, "discount"] == pytest.approx(1.5)
    assert result.error_row_count == 0


def test_missing_profit_stays_missing_and_negative_profit_is_not_an_error() -> None:
    frame = pd.DataFrame(
        {
            "order_date": ["2016-01-01", "2016-01-02", "2016-01-03"],
            "sales": ["5", "5", "5"],
            "cost": ["1", "1", "1"],
            "profit": ["", "-4", "n/a"],
        }
    )
    before = frame.copy()
    result = validate_retail_quality(frame, _mapping(frame.columns))
    assert "negative_profit" not in _rules(result)
    assert _one(result, "missing_profit")[0].severity == Severity.INFO
    assert "not calculated from cost" in _one(result, "missing_profit")[0].explanation
    assert pd.isna(result.canonical_frame.loc[0, "profit"])
    assert result.canonical_frame.loc[1, "profit"] == -4
    assert _one(result, "invalid_profit")[0].severity == Severity.WARNING
    assert result.error_row_count == 0
    pd.testing.assert_frame_equal(frame, before)


def test_full_duplicate_lines_are_warnings_and_repeated_orders_are_not() -> None:
    duplicated = pd.DataFrame(
        {
            "order_id": ["A", "A"],
            "order_date": ["2016-01-01", "2016-01-01"],
            "sales": ["5", "5"],
            "product_name": ["Chair", "Chair"],
        }
    )
    duplicate_result = validate_retail_quality(duplicated, _mapping(duplicated.columns))
    assert duplicate_result.warning_row_count == 2
    assert duplicate_result.input_row_count == 2
    assert duplicate_result.valid_row_count == 0
    assert "valid_rows" in export_validation_report(duplicate_result).summary_csv
    assert len(_one(duplicate_result, "duplicate_line")) == 2
    assert "legitimate" in _one(duplicate_result, "duplicate_line")[0].explanation
    assert len(duplicate_result.canonical_frame) == 2
    lines = pd.DataFrame(
        {
            "order_id": ["A", "A"],
            "order_date": ["2016-01-01", "2016-01-01"],
            "sales": ["5", "8"],
            "product_name": ["Chair", "Lamp"],
        }
    )
    repeated = validate_retail_quality(lines, _mapping(lines.columns))
    assert "duplicate_line" not in _rules(repeated)
    assert _one(repeated, "repeated_order_id")[0].severity == Severity.INFO
    assert repeated.status == STATUS_READY
    assert repeated.publishable
    assert list(repeated.canonical_frame["product_name"]) == ["Chair", "Lamp"]


def test_inconsistent_order_dates_and_customers_need_review() -> None:
    frame = pd.DataFrame(
        {
            "order_id": ["A", "A", "B"],
            "order_date": ["2016-01-01", "2016-01-02", "2016-01-03"],
            "customer_id": ["C1", "C2", "C3"],
            "sales": ["5", "6", "7"],
        }
    )
    result = validate_retail_quality(frame, _mapping(frame.columns))
    assert result.status == STATUS_REVIEW
    assert {issue.row_position for issue in _one(result, "inconsistent_order_date")} == {0, 1}
    assert {issue.row_position for issue in _one(result, "inconsistent_customer_id")} == {0, 1}
    assert all(issue.severity == Severity.WARNING for issue in _one(result, "inconsistent_order_date"))
    assert result.canonical_frame is not None
    assert len(result.canonical_frame) == 3


def test_ship_date_before_order_date_is_a_warning() -> None:
    frame = pd.DataFrame(
        {
            "order_date": ["2016-02-10", "2016-02-10"],
            "ship_date": ["2016-02-01", "2016-02-12"],
            "sales": ["5", "5"],
        }
    )
    result = validate_retail_quality(frame, _mapping(frame.columns))
    flagged = _one(result, "ship_before_order")
    assert len(flagged) == 1
    assert flagged[0].row_position == 0
    assert flagged[0].severity == Severity.WARNING
    assert "delivery" in flagged[0].explanation
    assert "ship_before_order" not in {issue.rule_id for issue in result.issues if issue.row_position == 1}


def test_missing_optional_identifiers_are_warnings_only_when_mapped() -> None:
    mapped = pd.DataFrame(
        {
            "order_date": ["2016-01-01"],
            "sales": ["5"],
            "customer_id": [""],
            "product_id": [None],
            "product_name": [" "],
        }
    )
    result = validate_retail_quality(mapped, _mapping(mapped.columns))
    assert _rules(result) >= {"missing_customer_id", "missing_product_id", "missing_product_name"}
    assert all(issue.severity == Severity.WARNING for issue in result.issues if issue.rule_id.startswith("missing_"))
    assert result.status == STATUS_REVIEW
    absent = validate_retail_quality(
        pd.DataFrame({"order_date": ["2016-01-01"], "sales": ["5"]}),
        {"order_date": "order_date", "sales": "sales"},
    )
    assert "missing_customer_id" not in _rules(absent)
    assert "profit_not_recorded" in _rules(absent)
    assert absent.publishable


def test_source_frame_row_positions_and_postal_text_stay_unchanged(tmp_path) -> None:
    path = tmp_path / "retail.csv"
    path.write_text(
        "Invoice Number,Transaction Date,Net Revenue,Postal Code\nA-1,2016-11-08,10,05408\n",
        encoding="utf-8",
    )
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    loaded = load_table(path)
    before = loaded.frame.copy()
    result = validate_retail_quality(loaded.frame, _mapping(tuple(loaded.frame.columns)))
    assert result.publishable
    assert result.canonical_frame.loc[0, "postal_code"] == "05408"
    assert result.canonical_frame["postal_code"].dtype == "string"
    pd.testing.assert_frame_equal(loaded.frame, before)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
    indexed = pd.DataFrame({"order_date": ["2016-01-01", ""], "sales": ["3", "4"]}, index=["first", "second"])
    indexed_before = indexed.copy()
    indexed_result = validate_retail_quality(indexed, _mapping(indexed.columns))
    missing = _one(indexed_result, "missing_order_date")[0]
    assert missing.row_position == 1
    assert missing.source_index == "second"
    assert list(indexed_result.canonical_frame.index) == ["first", "second"]
    pd.testing.assert_frame_equal(indexed, indexed_before)


def test_validation_report_export_uses_rule_ids(tmp_path) -> None:
    frame = pd.DataFrame({"order_date": ["2016-01-01"], "sales": ["-1"]})
    result = validate_retail_quality(frame, _mapping(frame.columns))
    exported = export_validation_report(result)
    issues_path = tmp_path / "issues.csv"
    summary_path = tmp_path / "summary.csv"
    issues_path.write_text(exported.issues_csv, encoding="utf-8")
    summary_path.write_text(exported.summary_csv, encoding="utf-8")
    issues = pd.read_csv(issues_path, dtype=str).set_index("rule_id")
    summary = pd.read_csv(summary_path, dtype=str)
    assert issues.loc["negative_sales", "severity"] == "WARNING"
    assert issues.loc["negative_sales", "row_position"] == "0"
    assert issues.loc["negative_sales", "field"] == "sales"
    assert str(issues.loc["negative_sales", "original_value"]) == "-1"
    assert "Review" in issues.loc["negative_sales", "action"]
    measures = summary.loc[summary["section"] == "summary"].set_index("key")["value"]
    assert measures["status"] == STATUS_REVIEW
    assert str(measures["input_rows"]) == "1"
    assert str(measures["warning_rows"]) == "1"
    assert measures["publishable"] == "no"
    assert summary.loc[summary["key"] == "negative_sales", "value"].iloc[0] == "1"


def test_issue_csv_neutralises_formula_text_and_keeps_negative_numbers() -> None:
    source = pd.DataFrame(
        {
            "order_date": ["2026-01-02", "2026-01-03", "2026-01-04", "2026-01-05", "2026-01-06", "2026-01-07"],
            "sales": ["=1+1", "+cmd", "-cmd", "@cmd", "-12.50", "-286397.02"],
            "order_id": ["=SUM(A1)", "B", "C", "D", "E", "F"],
        }
    )
    before = source.copy()
    result = validate_retail_quality(source, {column: column for column in source.columns})
    pd.testing.assert_frame_equal(source, before)
    exported = list(csv.DictReader(StringIO(export_validation_report(result).issues_csv)))
    originals = {row["original_value"] for row in exported}
    assert "'=1+1" in originals
    assert "'+cmd" in originals
    assert "'-cmd" in originals
    assert "'@cmd" in originals
    assert "-12.50" in originals
    assert "-286397.02" in originals
    assert "'=SUM(A1)" in {row["order_id"] for row in exported}
    assert source.loc[4, "sales"] == "-12.50"

    crafted = RetailValidation(
        status=STATUS_REVIEW,
        input_row_count=4,
        valid_row_count=1,
        warning_row_count=1,
        error_row_count=2,
        issue_counts=(("invalid_sales", 3), ("negative_sales", 1)),
        canonical_frame=source.copy(),
        issues=(
            RowIssue("negative_sales", Severity.WARNING, 0, "0", "A-1", "sales", "-1", "Sales is -1.", "Review it."),
            RowIssue("invalid_sales", Severity.ERROR, 1, " =2", " =ORDER", "sales", " =HYPERLINK()", "ordinary text", "Review it."),
            RowIssue("invalid_sales", Severity.ERROR, 2, "\t=2", "\r+id", "sales", "\t+1", "Chair", "Review it."),
            RowIssue("missing_profit", Severity.INFO, 3, None, None, "profit", None, "Profit is blank.", "Leave it."),
        ),
    )
    rows = list(csv.DictReader(StringIO(export_validation_report(crafted).issues_csv)))
    by_position = {row["row_position"]: row for row in rows}
    assert by_position["0"]["original_value"] == "-1"
    assert by_position["0"]["row_position"] == "0"
    assert by_position["1"]["original_value"] == "' =HYPERLINK()"
    assert by_position["1"]["order_id"] == "' =ORDER"
    assert by_position["1"]["source_index"] == "' =2"
    assert by_position["2"]["original_value"] == "'\t+1"
    assert by_position["2"]["order_id"] == "'\r+id"
    assert by_position["2"]["source_index"] == "'\t=2"
    assert by_position["3"]["original_value"] == ""
    assert by_position["1"]["explanation"] == "ordinary text"
    pd.testing.assert_frame_equal(source, before)


def test_unmapped_required_field_blocks_without_dropping_rows() -> None:
    frame = pd.DataFrame({"Invoice Number": ["A-1", "A-2"]})
    before = frame.copy()
    result = validate_retail_quality(frame, {"Invoice Number": "order_id"})
    assert result.status == STATUS_BLOCKED
    assert result.canonical_frame is None
    assert result.valid_row_count == 0
    assert result.input_row_count == 2
    assert {issue.rule_id for issue in result.issues} >= {"missing_required_column"}
    assert all(issue.row_position is None for issue in result.issues)
    pd.testing.assert_frame_equal(frame, before)


@optional_cleaned_sample
def test_sample_superstore_quality_keeps_the_published_totals() -> None:
    path = default_cleaned_path()
    if not path.is_file():
        pytest.skip("The cleaned Sample Superstore table is not on this machine.")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    loaded = load_canonical_dataset(path)
    totals = summarise_lines(loaded.frame)
    assert totals.line_count == 9994
    assert totals.order_count == 5009
    assert totals.sales_total == pytest.approx(2297200.86, abs=0.01)
    assert totals.profit_total == pytest.approx(286397.02, abs=0.01)
    assert totals.profit_margin == pytest.approx(totals.profit_total / totals.sales_total)
    raw = pd.read_csv(path, dtype=str)
    result = validate_retail_quality(raw, _mapping(tuple(raw.columns)))
    assert result.input_row_count == 9994
    assert result.error_row_count == 0
    duplicate_index = result.canonical_frame.index[result.canonical_frame.duplicated(keep=False)]
    assert list(raw.loc[duplicate_index, "Row ID"]) == ["3406", "3407"]
    assert result.warning_row_count == 2
    assert len(_one(result, "duplicate_line")) == 2
    assert result.status == STATUS_REVIEW
    assert not result.publishable
    assert result.with_warning_acceptance(True).publishable
    assert "negative_profit" not in _rules(result)
    negative = result.canonical_frame["profit"] < 0
    assert int(negative.sum()) == 1871
    checked = summarise_lines(result.canonical_frame)
    assert checked.line_count == 9994
    assert checked.order_count == 5009
    assert checked.sales_total == pytest.approx(2297200.86, abs=0.01)
    assert checked.profit_total == pytest.approx(286397.02, abs=0.01)
    assert checked.profit_margin == pytest.approx(0.124672, rel=1e-4)
    overview_margin = f"{checked.profit_margin:.1%}"
    assert overview_margin == "12.5%"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
    assert date(2014, 1, 3) == result.canonical_frame["order_date"].min().date()
