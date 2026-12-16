"""Profit contribution is a share only when selected profit is positive."""

from __future__ import annotations

from tests.optional_sample import optional_cleaned_sample
import io
from datetime import date

import pandas as pd
import pytest

from dashboard.canonical_loader import default_cleaned_path, load_canonical_dataset
from dashboard.customer_data import build_customers
from dashboard.discount_data import build_discounts
from dashboard.overview_data import slice_by_order_date
from dashboard.product_data import build_products
from dashboard.region_data import build_regions
from src.analytics.aggregates import summarise_lines
from src.analytics.customers import customer_performance
from src.analytics.discounts import discount_band_performance, discount_by_category
from src.analytics.products import category_performance, product_performance
from src.analytics.regions import regional_performance


def test_positive_profit_keeps_the_existing_share() -> None:
    frame = _frame(profit=(30.0, 10.0), sales=(40.0, 60.0))
    regions = regional_performance(frame).table.set_index("region")
    products = product_performance(frame).table.set_index("product_id")
    customers = customer_performance(frame).table.set_index("customer_id")
    bands = discount_band_performance(frame).table.set_index("discount_band")
    assert float(regions.loc["West", "profit_share"]) == pytest.approx(30 / 40)
    assert float(regions.loc["East", "profit_share"]) == pytest.approx(10 / 40)
    assert float(regions.loc["West", "sales_share"]) == pytest.approx(40 / 100)
    assert float(products.loc["P1", "profit_share"]) == pytest.approx(30 / 40)
    assert float(products.loc["P1", "cumulative_profit_share"]) == pytest.approx(30 / 40)
    assert float(products.loc["P2", "cumulative_profit_share"]) == pytest.approx(1)
    assert float(customers.loc["C1", "profit_share"]) == pytest.approx(30 / 40)
    assert float(bands.loc["Low", "profit_share"]) == pytest.approx(30 / 40)
    assert float(bands.loc["High", "profit_share"]) == pytest.approx(10 / 40)
    model = build_regions(frame, None, None, level="region")
    assert model.profit_contribution is not None
    assert model.profit_contribution.y_format == "percent"


def test_negative_total_profit_withholds_every_profit_share() -> None:
    frame = _frame(profit=(10.0, -30.0), sales=(100.0, 80.0))
    assert summarise_lines(frame).profit_total == -20
    _assert_withheld(frame, "unavailable because total profit is negative")
    regions = regional_performance(frame).table.set_index("region")
    assert float(regions.loc["West", "profit"]) == 10
    assert float(regions.loc["East", "profit"]) == -30
    assert float(regions.loc["West", "sales_share"]) == pytest.approx(100 / 180)
    assert float(regions.loc["East", "sales_share"]) == pytest.approx(80 / 180)
    products = product_performance(frame).table.set_index("product_id")
    assert products["cumulative_profit_share"].isna().all()
    assert float(products.loc["P1", "profit"]) == 10
    assert float(products.loc["P2", "profit"]) == -30
    categories = category_performance(frame).table.set_index("category")
    assert float(categories.loc["Furniture", "profit"]) == 10
    assert float(categories.loc["Office Supplies", "sales_share"]) == pytest.approx(80 / 180)


def test_zero_total_profit_withholds_every_profit_share() -> None:
    frame = _frame(profit=(5.0, -5.0), sales=(10.0, 20.0))
    assert summarise_lines(frame).profit_total == 0
    _assert_withheld(frame, "undefined because total profit is zero")
    regions = regional_performance(frame).table
    assert float(regions.loc[regions["region"].eq("West"), "sales_share"].iloc[0]) == pytest.approx(10 / 30)
    assert float(regions.loc[regions["region"].eq("West"), "profit"].iloc[0]) == 5


def test_missing_profit_is_not_given_a_zero_share() -> None:
    frame = _frame(profit=(None, 8.0), sales=(10.0, 30.0))
    regions = regional_performance(frame).table.set_index("region")
    assert pd.isna(regions.loc["West", "profit"])
    assert pd.isna(regions.loc["West", "profit_share"])
    assert float(regions.loc["East", "profit_share"]) == pytest.approx(1)
    assert float(regions.loc["West", "sales_share"]) == pytest.approx(10 / 40)
    assert float(regions.loc["East", "sales_share"]) == pytest.approx(30 / 40)
    products = product_performance(frame).table.set_index("product_id")
    assert pd.isna(products.loc["P1", "profit_share"])
    assert float(products.loc["P2", "profit_share"]) == pytest.approx(1)
    absent = _frame(profit=(None, None), sales=(10.0, 30.0)).drop(columns=["profit"])
    assert "profit_share" not in regional_performance(absent).table.columns
    assert "profit_share" not in product_performance(absent).table.columns


@optional_cleaned_sample
def test_dashboard_exports_and_loss_months_omit_profit_contribution() -> None:
    loss = _frame(profit=(10.0, -30.0), sales=(100.0, 80.0))
    regions = build_regions(loss, None, None, level="region")
    products = build_products(loss, None, None)
    customers = build_customers(loss, None, None)
    discounts = build_discounts(loss, None, None)
    assert regions.profit_contribution is None
    assert regions.top_by_profit is not None
    assert customers.profit_contribution is None
    assert customers.top_by_profit is not None
    assert discounts.profit_contribution is None
    for exported in (regions.contribution_csv, products.product_csv, customers.contribution_csv, discounts.band_csv):
        parsed = pd.read_csv(io.StringIO(exported or ""))
        assert "profit_share" in parsed.columns
        assert parsed["profit_share"].isna().all()
        assert parsed["sales_share"].notna().any()
        assert parsed["profit"].notna().any()

    published = load_canonical_dataset(default_cleaned_path()).frame
    full = regional_performance(published)
    total_profit = summarise_lines(published).profit_total
    assert total_profit == pytest.approx(286397.02, abs=0.01)
    assert full.table["profit_share"].notna().all()
    assert float(full.table["profit_share"].sum()) == pytest.approx(float(full.table["profit"].sum()) / float(total_profit or 1))
    for start, end in ((date(2014, 7, 1), date(2014, 7, 31)), (date(2015, 1, 1), date(2015, 1, 31))):
        scoped = slice_by_order_date(published, start, end)
        assert summarise_lines(scoped).profit_total < 0
        for table in (
            regional_performance(scoped).table,
            product_performance(scoped).table,
            customer_performance(scoped).table,
            discount_band_performance(scoped).table,
        ):
            assert table["profit_share"].isna().all()
            assert table["sales_share"].notna().any()
            assert table["profit"].notna().any()
        model = build_regions(published, start, end, level="region")
        assert model.profit_contribution is None
        exported = pd.read_csv(io.StringIO(model.contribution_csv))
        assert exported["profit_share"].isna().all()
        assert exported["sales_share"].notna().any()
        assert "unavailable because total profit is negative" in " ".join(model.notes)


def _assert_withheld(frame: pd.DataFrame, phrase: str) -> None:
    region_result = regional_performance(frame)
    product_result = product_performance(frame)
    customer_result = customer_performance(frame)
    discount_result = discount_by_category(frame)
    band_result = discount_band_performance(frame)
    for result in (region_result, product_result, customer_result, discount_result, band_result):
        assert phrase in (result.note or "")
        assert result.table["profit_share"].isna().all()
        assert result.table["sales_share"].notna().any()
        assert result.table["profit"].notna().any()


def _frame(*, profit: tuple[object, object], sales: tuple[float, float]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "order_id": ["A", "B"],
            "order_date": pd.to_datetime(["2015-01-05", "2015-01-06"]),
            "customer_id": ["C1", "C2"],
            "segment": ["Consumer", "Corporate"],
            "category": ["Furniture", "Office Supplies"],
            "region": ["West", "East"],
            "product_id": ["P1", "P2"],
            "product_name": ["Chair", "Paper"],
            "discount": [0.1, 0.5],
            "sales": list(sales),
            "profit": list(profit),
        }
    )
