"""Tests for the canonical retail schema, mapping, and validation."""

from __future__ import annotations

import pandas as pd
import pytest

from src.data.file_loader import load_table
from src.data.schema import (
    CONDITIONAL_FIELDS,
    EXPLICIT_DATE_FORMATS,
    GRAIN_DESCRIPTION,
    IDENTIFIER_FIELDS,
    REQUIRED_FIELDS,
    field_metadata,
    mapping_feedback,
    section_requirements,
    suggest_column_mapping,
    validate_assignment_pairs,
    validate_upload,
)
from tests.optional_sample import optional_cleaned_sample


def _canonical_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "order_date": ["2016-11-08", "2017-01-03"],
            "sales": ["261.96", "10.00"],
            "order_id": ["00010", "CA-2017-100"],
            "customer_id": ["CG-12520", "AB-100"],
            "product_id": ["SKU-001", "00123"],
            "postal_code": ["05408", "01841"],
            "profit": ["41.91", "-2.00"],
            "cost": ["20.00", "4.00"],
        }
    )


def test_valid_canonical_dataset_keeps_rows_and_does_not_derive_profit() -> None:
    uploaded = _canonical_frame()
    before = uploaded.copy()
    mapping = {column: column for column in uploaded.columns}
    result = validate_upload(uploaded, mapping)
    assert result.ok
    assert result.canonical_frame is not None
    assert len(result.canonical_frame) == len(uploaded)
    assert "profit" in result.canonical_frame.columns
    assert result.canonical_frame["profit"].tolist() == [41.91, -2.0]
    pd.testing.assert_frame_equal(uploaded, before)
    assert "order-line" in GRAIN_DESCRIPTION


def test_alternative_column_names_map_to_canonical_fields() -> None:
    suggestion = suggest_column_mapping(
        [
            "Invoice Number",
            "Purchase Date",
            "Revenue",
            "Net Income",
            "Total Cost",
            "Client ID",
            "SKU",
            "Units Sold",
        ]
    )
    accepted = {item.source_column: item.canonical_field for item in suggestion.accepted}
    assert accepted == {
        "Invoice Number": "order_id",
        "Purchase Date": "order_date",
        "Revenue": "sales",
        "Net Income": "profit",
        "Total Cost": "cost",
        "Client ID": "customer_id",
        "SKU": "product_id",
        "Units Sold": "quantity",
    }
    assert suggestion.ambiguous == ()


def test_case_and_whitespace_differences_match() -> None:
    suggestion = suggest_column_mapping(["  ORDER_DATE  ", "total-sales"])
    accepted = {item.source_column: item.canonical_field for item in suggestion.accepted}
    assert accepted == {"  ORDER_DATE  ": "order_date", "total-sales": "sales"}


def test_missing_mandatory_fields_are_reported() -> None:
    uploaded = pd.DataFrame({"Invoice Number": ["A-1"]})
    result = validate_upload(uploaded, {"Invoice Number": "order_id"})
    assert result.canonical_frame is None
    codes = {message.code for message in result.messages}
    assert codes == {"missing_required_field"}
    text = " ".join(message.message for message in result.messages)
    assert "order_date" in text
    assert "sales" in text


def test_duplicate_mappings_need_a_choice() -> None:
    uploaded = pd.DataFrame(
        {
            "Order Date": ["2016-01-01"],
            "Sales": ["10"],
            "Revenue": ["10"],
        }
    )
    result = validate_upload(
        uploaded,
        {"Order Date": "order_date", "Sales": "sales", "Revenue": "sales"},
    )
    assert result.canonical_frame is None
    assert any(message.code == "duplicate_mapping" for message in result.messages)
    assert "Choose one" in result.messages[0].message


def test_ambiguous_column_names_are_not_mapped_automatically() -> None:
    suggestion = suggest_column_mapping(["Date", "Amount", "Order Date", "Sales"])
    accepted = {item.canonical_field for item in suggestion.accepted}
    assert "order_date" in accepted
    assert "sales" in accepted
    ambiguous_sources = {item.source_columns for item in suggestion.ambiguous}
    assert ("Date",) in ambiguous_sources
    assert ("Amount",) in ambiguous_sources
    assert all("Confirm" in item.message for item in suggestion.ambiguous)


def test_duplicate_alias_columns_are_not_mapped_automatically() -> None:
    suggestion = suggest_column_mapping(["Sales", "Revenue", "Order Date"])
    assert [item.canonical_field for item in suggestion.accepted] == ["order_date"]
    assert suggestion.ambiguous[0].canonical_fields == ("sales",)
    assert suggestion.ambiguous[0].source_columns == ("Sales", "Revenue")


def test_invalid_numeric_values_are_reported_without_dropping_rows() -> None:
    uploaded = pd.DataFrame({"order_date": ["2016-01-01", "2016-01-02"], "sales": ["10", "n/a"]})
    result = validate_upload(uploaded, {"order_date": "order_date", "sales": "sales"})
    assert not result.ok
    assert result.canonical_frame is not None
    assert len(result.canonical_frame) == 2
    assert result.messages[0].code == "invalid_number"
    assert "n/a" in result.messages[0].message


def test_invalid_and_ambiguous_dates_are_reported() -> None:
    uploaded = pd.DataFrame(
        {"order_date": ["yesterday", "02/03/2016"], "sales": ["5", "5"]}
    )
    result = validate_upload(uploaded, {"order_date": "order_date", "sales": "sales"})
    assert not result.ok
    assert len(result.canonical_frame) == 2
    assert "not a recognized date" in result.messages[0].message
    assert "ambiguous calendar date" in result.messages[0].message
    explicit = validate_upload(
        uploaded.iloc[[1]],
        {"order_date": "order_date", "sales": "sales"},
        date_format="%m/%d/%Y",
    )
    assert explicit.ok
    assert str(explicit.canonical_frame.loc[1, "order_date"].date()) == "2016-02-03"


def test_missing_required_values_do_not_remove_rows() -> None:
    uploaded = pd.DataFrame({"order_date": ["2016-01-01", ""], "sales": ["8", None]})
    result = validate_upload(uploaded, {"order_date": "order_date", "sales": "sales"})
    assert not result.ok
    assert len(result.canonical_frame) == 2
    fields = {message.field for message in result.messages}
    assert fields == {"order_date", "sales"}
    assert all("not removed" in message.message for message in result.messages)


def test_identifier_fields_remain_strings() -> None:
    uploaded = _canonical_frame()
    mapping = {column: column for column in uploaded.columns}
    result = validate_upload(uploaded, mapping)
    frame = result.canonical_frame
    assert frame is not None
    for field in IDENTIFIER_FIELDS:
        assert frame[field].dtype == "string"
    assert frame.loc[0, "order_id"] == "00010"
    assert frame.loc[0, "postal_code"] == "05408"
    assert frame.loc[1, "postal_code"] == "01841"
    assert frame.loc[1, "product_id"] == "00123"


@pytest.mark.parametrize(
    ("column", "field"),
    [
        ("Client Code", "customer_id"),
        ("Buyer ID", "customer_id"),
        ("Account Number", "customer_id"),
        ("Product Group", "category"),
        ("Merchandise Category", "category"),
        ("Department", "category"),
    ],
)
def test_new_customer_and_category_aliases_map_to_one_field(column: str, field: str) -> None:
    suggestion = suggest_column_mapping([column])
    accepted = {item.source_column: item.canonical_field for item in suggestion.accepted}
    assert accepted == {column: field}
    assert suggestion.ambiguous == ()


def test_new_aliases_do_not_match_a_second_field() -> None:
    suggestion = suggest_column_mapping(["Client Code", "Product Group", "Amount", "Date"])
    accepted = {item.source_column: item.canonical_field for item in suggestion.accepted}
    assert accepted["Client Code"] == "customer_id"
    assert accepted["Product Group"] == "category"
    ambiguous = {item.source_columns: item.canonical_fields for item in suggestion.ambiguous}
    assert ambiguous[("Amount",)] == ("sales", "cost")
    assert ambiguous[("Date",)] == ("order_date", "ship_date")


def test_requested_aliases_map_once_and_existing_aliases_stay() -> None:
    expected = {
        "Invoice Number": "order_id",
        "Transaction Date": "order_date",
        "Net Revenue": "sales",
        "Gross Profit": "profit",
        "Client Code": "customer_id",
        "Item Description": "product_name",
        "Units Sold": "quantity",
    }
    suggestion = suggest_column_mapping(list(expected))
    accepted = {item.source_column: item.canonical_field for item in suggestion.accepted}
    assert accepted == expected
    assert suggestion.ambiguous == ()
    seen: dict[str, str] = {}
    for field in field_metadata():
        for alias in (field.name, *field.aliases):
            key = alias.casefold().replace("_", " ").replace("-", " ").replace("/", " ")
            key = " ".join(key.split())
            owner = seen.get(key)
            assert owner in {None, field.name}, f"{alias} also matches {owner}"
            seen[key] = field.name


def test_case_and_separator_normalization_for_new_aliases() -> None:
    suggestion = suggest_column_mapping(["net_revenue", "GROSS-PROFIT", "item/description"])
    accepted = {item.source_column: item.canonical_field for item in suggestion.accepted}
    assert accepted == {
        "net_revenue": "sales",
        "GROSS-PROFIT": "profit",
        "item/description": "product_name",
    }


def test_unknown_column_stays_unmapped_until_a_manual_choice() -> None:
    columns = ["Transaction Date", "Net Revenue", "Store Notes"]
    suggestion = suggest_column_mapping(columns)
    assert suggestion.unmapped == ("Store Notes",)
    mapping = {item.source_column: item.canonical_field for item in suggestion.accepted}
    notices = mapping_feedback(columns, mapping)
    assert any(message.code == "unknown_columns" and message.level == "info" for message in notices)
    manual = validate_upload(
        pd.DataFrame({"Store Notes": ["8"], "Transaction Date": ["2016-01-02"], "Net Revenue": ["3"]}),
        {"Store Notes": "quantity", "Transaction Date": "order_date", "Net Revenue": "sales"},
    )
    assert manual.ok
    assert manual.canonical_frame is not None
    assert manual.canonical_frame.loc[0, "quantity"] == 8


def test_one_source_cannot_map_to_two_canonical_fields() -> None:
    messages = validate_assignment_pairs(
        [("Invoice Number", "order_id"), ("Invoice Number", "customer_id"), ("Transaction Date", "order_date")],
        ["Invoice Number", "Transaction Date", "Net Revenue"],
    )
    assert any(message.code == "source_multiple_fields" and message.level == "error" for message in messages)
    assert any(message.code == "missing_required_field" and message.field == "sales" for message in messages)


def test_required_fields_block_and_conditional_fields_do_not() -> None:
    frame = pd.DataFrame({"Transaction Date": ["2016-04-01"], "Net Revenue": ["12.5"]})
    mapping = {"Transaction Date": "order_date", "Net Revenue": "sales"}
    result = validate_upload(frame, mapping)
    assert result.ok
    assert list(result.canonical_frame.columns) == ["order_date", "sales"]
    feedback = mapping_feedback(frame.columns, mapping)
    levels = {message.code: message.level for message in feedback}
    assert levels["conditional_unmapped"] == "info"
    assert "order_id" in next(message.message for message in feedback if message.code == "conditional_unmapped")
    assert "profit" in next(message.message for message in feedback if message.code == "conditional_unmapped")
    assert levels["optional_unmapped"] == "info"
    assert "customer_id" in next(message.message for message in feedback if message.code == "optional_unmapped")
    assert all(message.level != "error" for message in feedback)
    roles = {field.name: field.role.value for field in field_metadata()}
    assert roles["order_date"] == "required"
    assert roles["sales"] == "required"
    assert all(roles[name] == "conditional" for name in CONDITIONAL_FIELDS)
    assert set(REQUIRED_FIELDS) == {"order_date", "sales"}


def test_section_requirements_name_the_seven_dashboards() -> None:
    sections = section_requirements()
    assert [item.section for item in sections] == [
        "Overview",
        "Sales",
        "Products",
        "Customers",
        "Regions",
        "Discounts",
        "Shipping",
    ]
    by_name = {item.section: item for item in sections}
    assert by_name["Overview"].all_of == ("order_date", "sales")
    assert "product_name" in by_name["Products"].any_of
    assert by_name["Customers"].all_of == ("customer_id", "order_date", "sales")
    assert "ship_date" in by_name["Shipping"].any_of
    assert "profit" in by_name["Discounts"].conditional_fields


def test_explicit_date_formats_do_not_guess_an_ambiguous_date() -> None:
    uploaded = pd.DataFrame({"order_date": ["02/03/2016"], "sales": ["5"]})
    mapping = {"order_date": "order_date", "sales": "sales"}
    ambiguous = validate_upload(uploaded, mapping)
    assert not ambiguous.ok
    assert "ambiguous calendar date" in ambiguous.messages[0].message
    assert pd.isna(ambiguous.canonical_frame.loc[0, "order_date"])
    expected = {"%m/%d/%Y": "2016-02-03", "%d/%m/%Y": "2016-03-02", "%Y-%m-%d": None}
    assert tuple(pattern for _label, pattern in EXPLICIT_DATE_FORMATS) == tuple(expected)
    for pattern, iso in expected.items():
        parsed = validate_upload(uploaded, mapping, date_format=pattern)
        if iso is None:
            assert not parsed.ok
            assert pd.isna(parsed.canonical_frame.loc[0, "order_date"])
            continue
        assert parsed.ok
        assert str(parsed.canonical_frame.loc[0, "order_date"].date()) == iso
        assert uploaded.loc[0, "order_date"] == "02/03/2016"


def test_postal_code_from_a_temporary_csv_stays_text(tmp_path) -> None:
    path = tmp_path / "retail.csv"
    path.write_text(
        "Invoice Number,Transaction Date,Net Revenue,Postal Code\nA-1,2016-11-08,10,05408\n",
        encoding="utf-8",
    )
    loaded = load_table(path)
    assert loaded.frame.loc[0, "Postal Code"] == "05408"
    before = loaded.frame.copy()
    result = validate_upload(
        loaded.frame,
        {
            "Invoice Number": "order_id",
            "Transaction Date": "order_date",
            "Net Revenue": "sales",
            "Postal Code": "postal_code",
        },
    )
    assert result.ok
    assert result.canonical_frame is not None
    assert result.canonical_frame["postal_code"].dtype == "string"
    assert result.canonical_frame.loc[0, "postal_code"] == "05408"
    pd.testing.assert_frame_equal(loaded.frame, before)


@optional_cleaned_sample
def test_cleaned_sample_headers_map_to_the_canonical_fields() -> None:
    from dashboard.canonical_loader import default_cleaned_path

    path = default_cleaned_path()
    if not path.is_file():
        pytest.skip("The cleaned Sample Superstore table is not on this machine.")
    header = tuple(pd.read_csv(path, nrows=0).columns)
    suggestion = suggest_column_mapping(header)
    assert suggestion.ambiguous == ()
    accepted = {item.canonical_field for item in suggestion.accepted}
    assert {"order_id", "order_date", "sales", "profit", "postal_code"} <= accepted
    assert "cost" not in accepted
