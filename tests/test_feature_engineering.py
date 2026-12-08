"""Tests for derived Superstore features."""

from __future__ import annotations

import pandas as pd
import pytest

from src.data.feature_engineering import (
    add_features,
    assign_discount_band,
    calculate_profit_margin,
    calculate_sales_per_unit,
)


@pytest.mark.parametrize(
    ("discount", "band"),
    [
        ("0", "No discount"),
        ("0.00", "No discount"),
        ("0.10", "Low (0-20%]"),
        ("0.20", "Low (0-20%]"),
        ("0.32", "Medium (20-40%]"),
        ("0.40", "Medium (20-40%]"),
        ("0.45", "High (40-60%]"),
        ("0.60", "High (40-60%]"),
        ("0.70", "Deep (60-100%]"),
        ("0.80", "Deep (60-100%]"),
        ("1", "Deep (60-100%]"),
        ("1.10", "Outside 0-100%"),
    ],
)
def test_discount_band_boundaries(discount: str, band: str) -> None:
    assert assign_discount_band(discount) == band


def test_ratios_are_missing_when_the_denominator_is_zero() -> None:
    assert calculate_profit_margin("-5", "0") is None
    assert calculate_sales_per_unit("10", "0") is None
    assert calculate_profit_margin("41.9136", "261.96") == pytest.approx(41.9136 / 261.96)
    assert calculate_sales_per_unit("10", "2") == pytest.approx(5)


def test_add_features_uses_parsed_dates_and_keeps_financial_text() -> None:
    cleaned = pd.DataFrame(
        {
            "Order Date": pd.to_datetime(["11/8/2016"], format="%m/%d/%Y"),
            "Ship Date": pd.to_datetime(["11/11/2016"], format="%m/%d/%Y"),
            "Sales": ["261.96"],
            "Profit": ["-10.00"],
            "Quantity": ["2"],
            "Discount": ["0.20"],
        }
    )
    features = add_features(cleaned)
    assert features.loc[0, "order_year"] == 2016
    assert features.loc[0, "order_month"] == 11
    assert features.loc[0, "order_quarter"] == 4
    assert features.loc[0, "order_month_name"] == "November"
    assert features.loc[0, "shipping_days"] == 3
    assert features.loc[0, "discount_band"] == "Low (0-20%]"
    assert features.loc[0, "Sales"] == "261.96"
    assert features.loc[0, "Profit"] == "-10.00"
    assert features.loc[0, "profit_margin"] == pytest.approx(-10 / 261.96)
    assert features.loc[0, "sales_per_unit"] == pytest.approx(130.98)
