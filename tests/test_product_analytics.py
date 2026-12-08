"""Tests for canonical product analytics."""

from __future__ import annotations

import pandas as pd
import pytest

from src.analytics.input import AnalyticsDataError
from src.analytics.products import (
    bottom_products_by_profit,
    category_performance,
    loss_making_products,
    product_identity_conflicts,
    product_pareto,
    product_performance,
    subcategory_performance,
    top_products,
    top_products_by_profit,
)


def _shop() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "order_id": ["A", "A", "A", "B", "B", "B"],
            "product_id": ["P1", "P1", "P2", "P2", "P3", None],
            "product_name": ["Tea", "Tea", "Coffee", "Coffee", "Mug", "Loose"],
            "category": ["Grocery", "Grocery", "Grocery", "Grocery", "Home", "Grocery"],
            "sub_category": ["Leaves", "Leaves", "Beans", "Beans", "Cups", "Leaves"],
            "sales": [100.0, 10.0, 40.0, 20.0, 30.0, 8.0],
            "profit": [50.0, 0.0, -10.0, -30.0, 15.0, 2.0],
            "quantity": [2, 1, 1, 1, 3, 1],
        }
    )


def test_category_totals_use_lines_and_distinct_orders() -> None:
    frame = _shop()
    before = frame.copy()
    result = category_performance(frame)
    categories = result.table.set_index("category")
    assert result.grouping == ("category",)
    grocery = categories.loc["Grocery"]
    assert grocery["sales"] == 178
    assert grocery["profit"] == 12
    assert float(grocery["profit_margin"]) == pytest.approx(12 / 178)
    line_margins = (50 / 100, 0 / 10, -10 / 40, -30 / 20, 2 / 8)
    assert float(grocery["profit_margin"]) != pytest.approx(sum(line_margins) / len(line_margins))
    assert grocery["quantity"] == 6
    assert grocery["line_count"] == 5
    assert grocery["product_count"] == 2
    assert grocery["order_count"] == 2
    assert float(grocery["sales_share"]) == pytest.approx(178 / 208)
    assert categories.loc["Home", "sales"] == 30
    assert float(categories.loc["Home", "sales_share"]) == pytest.approx(30 / 208)
    assert bool(grocery["labeled"])
    pd.testing.assert_frame_equal(frame, before)


def test_subcategory_groups_within_category() -> None:
    result = subcategory_performance(_shop())
    assert result.grouping == ("category", "sub_category")
    assert result.note is not None
    assert "category and sub_category" in result.note
    rows = result.table.set_index(["category", "sub_category"])
    leaves = rows.loc[("Grocery", "Leaves")]
    assert leaves["sales"] == 118
    assert leaves["profit"] == 52
    assert leaves["line_count"] == 3
    assert leaves["product_count"] == 1
    assert leaves["order_count"] == 2
    assert rows.loc[("Grocery", "Beans"), "sales"] == 60
    assert rows.loc[("Grocery", "Beans"), "profit"] == -40
    assert rows.loc[("Home", "Cups"), "quantity"] == 3


def test_subcategory_without_category_explains_the_grouping() -> None:
    frame = pd.DataFrame(
        {
            "sub_category": ["Leaves", "Beans"],
            "sales": [5.0, 7.0],
        }
    )
    result = subcategory_performance(frame)
    assert result.grouping == ("sub_category",)
    assert result.note is not None
    assert "sub_category alone" in result.note
    assert list(result.table["sub_category"]) == ["Beans", "Leaves"]


def test_products_sum_lines_once_and_rank_contribution() -> None:
    result = product_performance(_shop())
    products = result.table.set_index("product_id")
    assert result.grouping == ("product_id",)
    assert result.unidentified_line_count == 1
    assert result.unidentified_sales == 8
    assert result.unidentified_profit == 2
    tea = products.loc["P1"]
    assert tea["product_name"] == "Tea"
    assert not bool(tea["name_conflict"])
    assert tea["sales"] == 110
    assert tea["profit"] == 50
    assert float(tea["profit_margin"]) == pytest.approx(50 / 110)
    assert tea["quantity"] == 3
    assert tea["line_count"] == 2
    assert tea["order_count"] == 1
    assert float(tea["sales_share"]) == pytest.approx(110 / 208)
    assert float(tea["cumulative_sales_share"]) == pytest.approx(110 / 208)
    assert int(tea["sales_rank"]) == 1
    assert float(tea["profit_share"]) == pytest.approx(50 / 27)
    assert float(tea["cumulative_profit_share"]) == pytest.approx(50 / 27)
    assert products.loc["P2", "sales"] == 60
    assert products.loc["P2", "profit"] == -40
    assert products.loc["P2", "order_count"] == 2
    assert float(products.loc["P2", "cumulative_sales_share"]) == pytest.approx(170 / 208)
    assert float(products.loc["P3", "cumulative_sales_share"]) == pytest.approx(200 / 208)
    assert int(products.loc["P3", "profit_rank"]) == 2
    assert float(products.loc["P3", "cumulative_profit_share"]) == pytest.approx(65 / 27)
    assert float(products.loc["P2", "cumulative_profit_share"]) == pytest.approx(25 / 27)
    assert "P-missing" not in products.index
    pareto = product_pareto(_shop()).table
    assert list(pareto["product_id"]) == ["P1", "P2", "P3"]


def test_top_bottom_and_loss_making_products_are_configurable() -> None:
    frame = _shop()
    assert list(top_products(frame, limit=1)["product_id"]) == ["P1"]
    assert list(top_products(frame)["product_id"]) == ["P1", "P2", "P3"]
    assert list(top_products_by_profit(frame, limit=2)["product_id"]) == ["P1", "P3"]
    assert list(bottom_products_by_profit(frame, limit=1)["product_id"]) == ["P2"]
    losses = loss_making_products(frame)
    assert list(losses["product_id"]) == ["P2"]
    assert losses.loc[0, "profit"] == -40
    with pytest.raises(AnalyticsDataError) as caught:
        top_products(frame, limit=0)
    assert caught.value.code == "invalid_input"


def test_conflicting_names_stay_unresolved() -> None:
    frame = pd.DataFrame(
        {
            "product_id": ["P9", "P9", "P1"],
            "product_name": ["Blue Pen", "Red Pen", "Tea"],
            "category": ["Stationery", "Stationery", "Grocery"],
            "sales": [5.0, 7.0, 4.0],
            "profit": [1.0, 1.0, 1.0],
        }
    )
    products = product_performance(frame)
    row = products.table.set_index("product_id").loc["P9"]
    assert pd.isna(row["product_name"])
    assert bool(row["name_conflict"])
    assert row["sales"] == 12
    assert products.note is not None
    assert "left unresolved" in products.note
    conflicts = product_identity_conflicts(frame)
    assert list(conflicts["product_name"]) == ["Blue Pen", "Red Pen"]
    assert list(conflicts["line_count"]) == [1, 1]
    assert "Tea" not in set(conflicts["product_name"])


def test_missing_product_ids_are_not_one_product() -> None:
    frame = pd.DataFrame(
        {
            "product_id": [None, None, "P1"],
            "product_name": ["One", "Two", "Tea"],
            "sales": [4.0, 6.0, 10.0],
        }
    )
    result = product_performance(frame)
    assert list(result.table["product_id"]) == ["P1"]
    assert result.unidentified_line_count == 2
    assert result.unidentified_sales == 10
    assert result.note is not None
    assert "not treated as one product" in result.note
    assert float(result.table.loc[0, "sales_share"]) == pytest.approx(0.5)


def test_product_name_groups_when_product_id_is_absent() -> None:
    frame = pd.DataFrame(
        {
            "product_name": ["Tea", "Tea", "Mug"],
            "sales": [3.0, 5.0, 2.0],
            "profit": [1.0, 1.0, -4.0],
        }
    )
    result = product_performance(frame)
    assert result.grouping == ("product_name",)
    assert result.note is not None
    assert "grouped by product_name" in result.note
    products = result.table.set_index("product_name")
    assert products.loc["Tea", "sales"] == 8
    assert products.loc["Tea", "line_count"] == 2
    assert list(loss_making_products(frame)["product_name"]) == ["Mug"]


def test_missing_optional_fields_and_zero_sales() -> None:
    bare = pd.DataFrame({"category": ["Grocery", None], "sales": [10.0, 5.0]})
    categories = category_performance(bare)
    assert "profit" not in categories.table.columns
    assert "quantity" not in categories.table.columns
    assert "order_count" not in categories.table.columns
    assert "product_count" not in categories.table.columns
    unlabeled = categories.table.loc[~categories.table["labeled"]]
    assert len(unlabeled) == 1
    assert unlabeled.iloc[0]["sales"] == 5
    assert categories.note is not None
    assert "unlabeled" in categories.note

    named = pd.DataFrame({"product_id": ["P1", "P2"], "sales": [0.0, 10.0], "profit": [3.0, 1.0]})
    products = product_performance(named).table.set_index("product_id")
    assert products.loc["P2", "sales_share"] == pytest.approx(1)
    assert products.loc["P1", "sales_share"] == 0
    assert pd.isna(products.loc["P1", "profit_margin"])

    zeros = pd.DataFrame({"product_name": ["A", "B"], "sales": [0.0, 0.0], "profit": [2.0, -2.0]})
    zero_result = product_performance(zeros)
    assert zero_result.note is not None
    assert "total sales are zero" in zero_result.note
    assert "total profit is zero" in zero_result.note
    assert zero_result.table["sales_share"].isna().all()
    assert zero_result.table["profit_share"].isna().all()

    partial = pd.DataFrame(
        {"product_name": ["Tea", "Tea"], "category": ["Grocery", "Grocery"], "sales": [9.0, None]}
    )
    before = partial.copy()
    category = category_performance(partial).table.iloc[0]
    assert category["line_count"] == 2
    assert category["sales"] == 9
    product = product_performance(partial).table.iloc[0]
    assert product["line_count"] == 2
    assert product["sales"] == 9
    pd.testing.assert_frame_equal(partial, before)


def test_profit_rankings_require_profit_and_product_fields_are_explained() -> None:
    frame = pd.DataFrame({"product_name": ["Tea"], "category": ["Grocery"], "sales": [8.0]})
    assert "profit" not in product_performance(frame).table.columns
    with pytest.raises(AnalyticsDataError) as missing_profit:
        top_products_by_profit(frame)
    assert missing_profit.value.code == "missing_field"
    with pytest.raises(AnalyticsDataError):
        bottom_products_by_profit(frame)
    with pytest.raises(AnalyticsDataError):
        loss_making_products(frame)
    with pytest.raises(AnalyticsDataError) as missing_product:
        product_performance(pd.DataFrame({"category": ["Grocery"], "sales": [8.0]}))
    assert missing_product.value.code == "missing_field"
    assert "product_id or product_name" in str(missing_product.value)
    with pytest.raises(AnalyticsDataError) as kaggle:
        category_performance(pd.DataFrame({"Category": ["Grocery"], "Sales": [8.0]}))
    assert kaggle.value.code == "missing_field"


def test_product_calls_leave_the_input_unchanged() -> None:
    frame = _shop()
    before = frame.copy()
    category_performance(frame)
    subcategory_performance(frame)
    product_performance(frame)
    product_pareto(frame)
    top_products(frame)
    top_products_by_profit(frame)
    bottom_products_by_profit(frame)
    loss_making_products(frame)
    product_identity_conflicts(frame)
    pd.testing.assert_frame_equal(frame, before)
