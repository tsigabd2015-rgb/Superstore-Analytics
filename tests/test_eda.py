"""Tests for order-aware Superstore EDA measures."""

from __future__ import annotations

import pandas as pd
import pytest

from src.analytics.eda import (
    _customer_activity,
    aggregate_margin,
    build_orders,
    product_performance,
    quintile_score,
    rfm_reference_date,
    validate_tables,
    yearly_performance,
)


def _lines() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Row ID": ["1", "2", "3", "4", "5"],
            "Order ID": ["O1", "O1", "O2", "O3", "O4"],
            "Order Date": pd.to_datetime(
                ["2016-01-15", "2016-01-15", "2016-06-01", "2017-01-20", "2017-03-01"]
            ),
            "Customer ID": ["C1", "C1", "C1", "C2", "C3"],
            "Customer Name": ["Ada", "Ada", "Ada", "Bea", "Cam"],
            "Product Name": ["Alpha", "Beta", "Alpha", "Alpha", "Gamma"],
            "Category": ["Furniture", "Furniture", "Office Supplies", "Furniture", "Technology"],
            "Sub-Category": ["Chairs", "Tables", "Paper", "Chairs", "Phones"],
            "Segment": ["Consumer", "Consumer", "Consumer", "Corporate", "Home Office"],
            "Region": ["West", "West", "West", "East", "South"],
            "State": ["California", "California", "California", "New York", "Texas"],
            "City": ["Los Angeles", "Los Angeles", "Los Angeles", "New York City", "Houston"],
            "Ship Mode": ["Standard Class"] * 5,
            "Sales": [100.0, 50.0, 80.0, 40.0, 20.0],
            "Profit": [20.0, -10.0, 8.0, 4.0, -5.0],
            "Quantity": [2, 1, 1, 1, 1],
            "Discount": [0.0, 0.2, 0.0, 0.1, 0.8],
            "order_year": [2016, 2016, 2016, 2017, 2017],
            "order_month": [1, 1, 6, 1, 3],
            "order_month_name": ["January", "January", "June", "January", "March"],
            "shipping_days": [4, 4, 2, 5, 0],
            "discount_band": [
                "No discount",
                "Low (0-20%]",
                "No discount",
                "Low (0-20%]",
                "Deep (60-100%]",
            ],
            "Postal Code": ["90001", "90001", "90001", "10001", "77001"],
        }
    )


def test_aggregate_margin_uses_totals_not_the_average_of_ratios() -> None:
    profit = pd.Series([20.0, -10.0])
    sales = pd.Series([100.0, 50.0])
    assert aggregate_margin(profit, sales) == pytest.approx(10 / 150)
    assert aggregate_margin(profit, sales) != pytest.approx((0.2 + -0.2) / 2)


def test_order_and_customer_counts_do_not_double_count_lines() -> None:
    lines = _lines()
    before = lines.copy()
    orders = build_orders(lines)
    assert len(orders) == 4
    assert orders.loc[orders["Order ID"].eq("O1"), "sales"].item() == pytest.approx(150)
    assert orders.loc[orders["Order ID"].eq("O1"), "line_count"].item() == 2
    reference = rfm_reference_date(orders["order_date"])
    customers = _customer_activity(orders)
    customers["recency_days"] = (reference - customers["last_order"]).dt.days
    assert len(customers) == 3
    ada = customers.loc[customers["customer_id"].eq("C1")].iloc[0]
    assert ada["orders"] == 2
    assert ada["sales"] == pytest.approx(230)
    assert ada["average_order_value"] == pytest.approx(115)
    assert bool(ada["repeat_customer"]) is True
    assert reference == pd.Timestamp("2017-03-02")
    assert ada["recency_days"] == (reference - pd.Timestamp("2016-06-01")).days
    pd.testing.assert_frame_equal(lines, before)


def test_average_order_value_uses_distinct_orders() -> None:
    orders = build_orders(_lines())
    overall = orders["sales"].sum() / len(orders)
    assert overall == pytest.approx(290 / 4)
    assert overall != pytest.approx(290 / 5)


def test_yoy_growth_requires_two_complete_years() -> None:
    lines = _lines()
    yearly = yearly_performance(lines)
    assert yearly["sales_yoy"].isna().all()
    complete = pd.concat(
        [
            lines.assign(order_year=2016, order_month=month, Sales=100.0, Profit=10.0)
            for month in range(1, 13)
        ]
        + [
            lines.assign(order_year=2017, order_month=month, Sales=150.0, Profit=20.0)
            for month in range(1, 13)
        ],
        ignore_index=True,
    )
    compared = yearly_performance(complete)
    growth = compared.loc[compared["order_year"].eq(2017), "sales_yoy"].item()
    assert growth == pytest.approx(0.5)
    assert pd.isna(compared.loc[compared["order_year"].eq(2016), "sales_yoy"].item())


def test_quintile_score_gives_five_to_the_favorable_end() -> None:
    values = pd.Series([10, 20, 30, 40, 50])
    assert int(quintile_score(values, higher_is_better=True).iloc[-1]) == 5
    assert int(quintile_score(values, higher_is_better=False).iloc[0]) == 5


def test_loss_making_products_are_ranked_by_total_profit() -> None:
    products = product_performance(_lines())
    alpha = products.loc[products["Product Name"].eq("Alpha")].iloc[0]
    assert alpha["profit"] == pytest.approx(32)
    assert alpha["margin"] == pytest.approx(32 / 220)
    losses = products.loc[products["profit"] < 0, "Product Name"]
    assert set(losses) == {"Beta", "Gamma"}


def test_validate_tables_rejects_a_row_mismatch() -> None:
    lines = _lines()
    other = lines.drop(index=0)
    with pytest.raises(ValueError, match="Row counts"):
        validate_tables(lines, other)


def test_zero_sales_margin_is_rejected() -> None:
    with pytest.raises(ValueError, match="zero"):
        aggregate_margin(pd.Series([1.0]), pd.Series([0.0]))
