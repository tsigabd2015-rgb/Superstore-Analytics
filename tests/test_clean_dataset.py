"""Tests for Superstore cleaning rules and postal-count reconciliation."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.data.clean_dataset import (
    clean_frame,
    product_name_conflicts,
    reconcile_postal_counts,
    restore_postal_code,
)


def test_restore_postal_code_pads_only_confirmed_northeastern_codes() -> None:
    assert restore_postal_code("1841", "Massachusetts") == "01841"
    assert restore_postal_code("05408", "Vermont") == "05408"
    assert restore_postal_code("10001", "New York") == "10001"
    assert restore_postal_code("1841", "Ohio") == "1841"


def test_clean_frame_trims_names_and_keeps_negative_profit() -> None:
    raw = pd.DataFrame(
        {
            "Row ID": ["1", "2"],
            "Order ID": ["A", "B"],
            "Order Date": ["11/8/2016", "1/3/2014"],
            "Ship Date": ["11/11/2016", "1/7/2014"],
            "State": ["Massachusetts", "Vermont"],
            "Postal Code": ["1841", "05408"],
            "Product ID": ["P-1", "P-1"],
            "Product Name": [" Chair ", "Desk"],
            "Sales": ["10.00", "5.00"],
            "Profit": ["-2.00", "1.00"],
            "Quantity": ["2", "1"],
            "Discount": ["0.2", "0"],
        }
    )
    cleaned = clean_frame(raw)
    assert list(cleaned["Row ID"]) == ["1", "2"]
    assert cleaned.loc[0, "Postal Code"] == "01841"
    assert cleaned.loc[1, "Postal Code"] == "05408"
    assert cleaned.loc[0, "Product Name"] == "Chair"
    assert cleaned.loc[0, "Profit"] == "-2.00"
    assert cleaned.loc[0, "Sales"] == "10.00"
    assert str(cleaned.loc[0, "Order Date"].date()) == "2016-11-08"


def test_product_conflicts_keep_every_substantive_name() -> None:
    raw = pd.DataFrame(
        {
            "Product ID": ["P-1", "P-1", "P-1", "P-2"],
            "Product Name": ["Alpha", "Beta", "Alpha", "Only"],
        }
    )
    conflicts = product_name_conflicts(raw)
    assert list(conflicts["Product ID"]) == ["P-1", "P-1"]
    assert list(conflicts["Product Name"]) == ["Alpha", "Beta"]
    assert list(conflicts["transaction_frequency"]) == [2, 1]


def test_postal_reconciliation_separates_records_from_leading_zero(
    tmp_path: Path,
) -> None:
    csv_path = tmp_path / "postal.csv"
    csv_path.write_text(
        "Postal Code\n05408\n05408\n1841\n10001\n",
        encoding="latin1",
    )
    reconciliation = reconcile_postal_counts(csv_path)
    assert reconciliation.integer_short_records == 3
    assert reconciliation.integer_short_distinct == 2
    assert reconciliation.text_short_records == 1
    assert reconciliation.text_short_distinct == 1
    assert reconciliation.leading_zero_records == 2
    assert reconciliation.leading_zero_codes == ("05408",)
    assert reconciliation.records_reconcile
