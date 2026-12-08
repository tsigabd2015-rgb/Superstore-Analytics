"""Tests for the canonical retail schema, mapping, and validation."""

from __future__ import annotations

import pandas as pd
import pytest

from src.data.schema import (
    GRAIN_DESCRIPTION,
    IDENTIFIER_FIELDS,
    suggest_column_mapping,
    validate_upload,
)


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
