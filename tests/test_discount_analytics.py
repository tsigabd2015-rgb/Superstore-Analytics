"""Tests for canonical discount analytics."""

from __future__ import annotations

import pandas as pd
import pytest

from src.analytics.capabilities import available_capability_names
from src.analytics.discounts import (
    DEFAULT_DISCOUNT_BANDS,
    DiscountBand,
    discount_band_for,
    discount_band_performance,
    discount_by_category,
    discount_by_customer_segment,
    discount_by_product,
    discount_by_region,
    discount_distribution,
    discount_overview,
    discount_profitability,
)
from src.analytics.input import AnalyticsDataError


def _shop() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "order_id": ["O1", "O1", "O2", "O3", "O4", "O5", "O6", None],
            "discount": [0.10, 0.10, 0.0, 0.25, 0.50, None, -0.2, 0.05],
            "sales": [50.0, 10.0, 30.0, 20.0, 10.0, 8.0, 4.0, 6.0],
            "profit": [10.0, -2.0, 5.0, -15.0, 1.0, 2.0, 1.0, 1.0],
            "quantity": [2, 1, 1, 1, 1, 1, 1, 1],
            "category": ["Furniture", "Furniture", "Office", "Furniture", "Office", "Furniture", "Office", None],
            "region": ["West", "West", "East", "West", "East", "West", "East", None],
            "segment": ["Consumer", "Consumer", "Corporate", "Consumer", "Home", "Consumer", "Corporate", None],
        }
    )


def test_discount_band_boundaries_and_unscaled_values() -> None:
    assert [band.name for band in DEFAULT_DISCOUNT_BANDS] == [
        "No Discount",
        "Low",
        "Moderate",
        "High",
        "Very High",
    ]
    assert discount_band_for(0) == "No Discount"
    assert discount_band_for(0.0) == "No Discount"
    assert discount_band_for(0.05) == "Low"
    assert discount_band_for(0.10) == "Low"
    assert discount_band_for(0.20) == "Low"
    assert discount_band_for(0.2000001) == "Moderate"
    assert discount_band_for(0.40) == "Moderate"
    assert discount_band_for(0.4000001) == "High"
    assert discount_band_for(0.60) == "High"
    assert discount_band_for(0.6000001) == "Very High"
    assert discount_band_for(1) == "Very High"
    assert discount_band_for(1.0) == "Very High"
    assert discount_band_for(1.0000001) is None
    assert discount_band_for(10) is None
    assert discount_band_for(10) != "Low"
    assert discount_band_for(-0.01) is None
    assert discount_band_for(None) is None
    assert discount_band_for(float("inf")) is None
    custom = (
        DiscountBand("No discount", 0.0, 0.0),
        DiscountBand("To 50", 0.0, 0.5),
        DiscountBand("Above 50", 0.5, None),
    )
    assert discount_band_for(0.25, custom) == "To 50"
    assert discount_band_for(0.50, custom) == "To 50"
    assert discount_band_for(0.51, custom) == "Above 50"
    with pytest.raises(AnalyticsDataError) as overlap:
        discount_band_for(
            0.15,
            (
                DiscountBand("Wide", 0.0, 0.20),
                DiscountBand("Overlap", 0.10, 0.30),
            ),
        )
    assert overlap.value.code == "invalid_input"


def test_overview_separates_zero_missing_and_invalid_discounts() -> None:
    frame = _shop()
    before = frame.copy()
    overview = discount_overview(frame)
    assert overview.sales_total == 138
    assert overview.profit_total == 3
    assert overview.profit_margin == pytest.approx(3 / 138)
    assert overview.line_count == 8
    assert overview.average_discount == pytest.approx(1 / 6)
    assert overview.median_discount == pytest.approx(0.10)
    assert overview.discounted_line_count == 5
    assert overview.discounted_line_share == pytest.approx(5 / 8)
    assert overview.discounted_order_count == 3
    assert overview.zero_discount_line_count == 1
    assert overview.missing_discount_count == 1
    assert overview.invalid_discount_count == 1
    assert overview.note is not None
    assert "not treated as zero" in overview.note
    assert "do not show that discount caused" in overview.note
    pd.testing.assert_frame_equal(frame, before)


def test_distribution_and_bands_count_each_order_once() -> None:
    distribution = discount_distribution(_shop()).table.set_index("discount")
    assert distribution.loc[0.0, "sales"] == 30
    assert distribution.loc[0.10, "sales"] == 60
    assert distribution.loc[0.10, "line_count"] == 2
    assert int(distribution.loc[0.10, "order_count"]) == 1
    assert  pd.isna(distribution.index).sum() == 0

    bands = discount_band_performance(_shop())
    by_band = bands.table.set_index("discount_band")
    assert list(bands.table["discount_band"]) == ["No Discount", "Low", "Moderate", "High"]
    low = by_band.loc["Low"]
    assert low["sales"] == 66
    assert low["profit"] == 9
    assert float(low["profit_margin"]) == pytest.approx(9 / 66)
    line_mean = ((10 / 50) + (-2 / 10) + (1 / 6)) / 3
    assert float(low["profit_margin"]) != pytest.approx(line_mean)
    assert low["quantity"] == 4
    assert low["line_count"] == 3
    assert int(low["order_count"]) == 1
    assert float(low["sales_share"]) == pytest.approx(66 / 138)
    assert by_band.loc["Moderate", "profit"] == -15
    assert bands.missing_line_count == 1
    assert bands.missing_sales == 8
    assert bands.invalid_line_count == 1
    assert bands.invalid_sales == 4
    profitability = discount_profitability(_shop())
    assert list(profitability.negative_bands["discount_band"]) == ["Moderate"]
    assert set(profitability.positive_bands["discount_band"]) == {"No Discount", "Low", "High"}


def test_split_orders_are_not_assigned_to_one_band() -> None:
    frame = pd.DataFrame(
        {
            "order_id": ["O1", "O1"],
            "discount": [0.0, 0.25],
            "sales": [10.0, 12.0],
            "profit": [1.0, -4.0],
        }
    )
    bands = discount_band_performance(frame)
    assert bands.split_order_count == 1
    assert bands.table["order_count"].eq(0).all()
    assert bands.table.set_index("discount_band").loc["No Discount", "sales"] == 10
    assert bands.table.set_index("discount_band").loc["Moderate", "sales"] == 12


def test_category_region_and_segment_breakdowns() -> None:
    categories = discount_by_category(_shop())
    furniture = categories.table.set_index(["category", "discount_band"])
    assert furniture.loc[("Furniture", "Low"), "sales"] == 60
    assert furniture.loc[("Furniture", "Low"), "line_count"] == 2
    assert int(furniture.loc[("Furniture", "Low"), "order_count"]) == 1
    assert furniture.loc[("Furniture", "Moderate"), "profit"] == -15
    assert categories.unlabeled_sales == 6
    assert categories.missing_sales == 8
    regions = discount_by_region(_shop()).table.set_index("region")
    assert regions.loc["West", "sales"] == 88
    assert regions.loc["West", "profit"] == -5
    assert regions.loc["West", "average_discount"] == pytest.approx(0.15)
    assert int(regions.loc["West", "order_count"]) == 3
    assert regions.loc["East", "sales"] == 44
    assert regions.loc["East", "average_discount"] == pytest.approx(0.25)
    segments = discount_by_customer_segment(_shop()).table.set_index("segment")
    assert segments.loc["Consumer", "sales"] == 88
    assert segments.loc["Corporate", "average_discount"] == pytest.approx(0.0)
    assert segments.loc["Consumer", "profit_margin"] == pytest.approx((10 - 2 - 15 + 2) / 88)
    assert segments.loc["Corporate", "discounted_sales"] == 0
    assert segments.loc["Consumer", "discounted_sales_share"] == pytest.approx(80 / 138)
    assert int(segments.loc["Consumer", "order_count"]) == 3
    assert "Home" in segments.index


def test_product_discounts_skip_small_samples_zero_sales_and_missing_values() -> None:
    rows = []
    for index in range(5):
        rows.append(
            {
                "order_id": f"A{index}",
                "product_id": "Chair",
                "product_name": "Chair",
                "discount": 0.5,
                "sales": 20.0,
                "profit": -2.0,
                "quantity": 1,
            }
        )
        rows.append(
            {
                "order_id": f"B{index}",
                "product_id": "Paper",
                "product_name": "Paper",
                "discount": 0.0,
                "sales": 10.0,
                "profit": 4.0,
                "quantity": 2,
            }
        )
    rows.append(
        {
            "order_id": "Z",
            "product_id": "Empty",
            "product_name": "Empty",
            "discount": 0.2,
            "sales": 0.0,
            "profit": 3.0,
            "quantity": 1,
        }
    )
    rows.append(
        {
            "order_id": "M",
            "product_id": "Missing",
            "product_name": "Missing",
            "discount": None,
            "sales": 8.0,
            "profit": 1.0,
            "quantity": 1,
        }
    )
    rows.append(
        {
            "order_id": "S",
            "product_id": "Tiny",
            "product_name": "Tiny",
            "discount": 0.9,
            "sales": 4.0,
            "profit": -1.0,
            "quantity": 1,
        }
    )
    result = discount_by_product(pd.DataFrame(rows))
    table = result.table.set_index("product_id")
    assert table.loc["Chair", "average_discount"] == pytest.approx(0.5)
    assert table.loc["Chair", "profit"] == -10
    assert table.loc["Chair", "quantity"] == 5
    assert int(table.loc["Chair", "order_count"]) == 5
    assert pd.isna(table.loc["Empty", "profit_margin"])
    assert pd.isna(table.loc["Missing", "average_discount"])
    assert table.loc["Tiny", "line_count"] == 1
    assert "do not show that discount caused the profit" in (result.note or "")
    absent = discount_by_product(pd.DataFrame({"discount": [0.1], "sales": [5.0]}))
    assert absent.table.empty
    assert "product_id or product_name" in (absent.note or "")


def test_optional_fields_zero_sales_and_capability_rule() -> None:
    bare = pd.DataFrame({"discount": [0.0, 0.2], "sales": [5.0, 5.0]})
    overview = discount_overview(bare)
    assert overview.profit_total is None
    assert overview.profit_margin is None
    assert overview.discounted_order_count is None
    assert "order_id" in (overview.note or "")
    assert "profit" not in discount_band_performance(bare).table.columns
    category = discount_by_category(bare)
    region = discount_by_region(bare)
    segment = discount_by_customer_segment(bare)
    assert category.table.empty
    assert "No category labels" in (category.note or "")
    assert region.table.empty
    assert segment.table.empty
    with pytest.raises(AnalyticsDataError) as missing_profit:
        discount_profitability(bare)
    assert missing_profit.value.code == "missing_field"
    zeros = pd.DataFrame(
        {
            "order_id": ["O1", "O2"],
            "discount": [0.10, 0.0],
            "sales": [0.0, 0.0],
            "profit": [4.0, -4.0],
        }
    )
    zero_bands = discount_band_performance(zeros)
    assert zero_bands.table["sales_share"].isna().all()
    assert zero_bands.table["profit_share"].isna().all()
    assert discount_overview(zeros).profit_margin is None
    with pytest.raises(AnalyticsDataError) as invalid:
        discount_overview(pd.DataFrame({"discount": ["10%"], "sales": [5.0]}))
    assert invalid.value.code == "invalid_type"
    enabled = available_capability_names(pd.DataFrame({"discount": [0.1], "sales": [5.0]}))
    assert "discount" in enabled
    assert "sales" not in enabled
    assert "product" not in enabled
    assert "customer" not in enabled
    assert "regional" not in enabled
    assert "shipping" not in enabled
    assert "profitability" not in enabled
    assert "discount" not in available_capability_names(pd.DataFrame({"sales": [5.0]}))
    assert "discount" not in available_capability_names(pd.DataFrame({"discount": [0.1]}))


def test_custom_bands_and_unchanged_input() -> None:
    custom = (
        DiscountBand("No discount", 0.0, 0.0),
        DiscountBand("To 50", 0.0, 0.5),
        DiscountBand("Above 50", 0.5, None),
    )
    bands = discount_band_performance(_shop(), custom).table
    assert set(bands["discount_band"]) == {"No discount", "To 50"}
    assert bands.set_index("discount_band").loc["To 50", "sales"] == 96
    frame = _shop()
    before = frame.copy()
    discount_overview(frame)
    discount_distribution(frame)
    discount_band_performance(frame)
    discount_profitability(frame)
    discount_by_category(frame)
    discount_by_region(frame)
    discount_by_customer_segment(frame)
    pd.testing.assert_frame_equal(frame, before)
