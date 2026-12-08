"""Tests for canonical customer analytics."""

from __future__ import annotations

import pandas as pd
import pytest

from src.analytics.capabilities import available_capability_names
from src.analytics.customers import (
    ambiguous_orders,
    assign_customer_segment,
    customer_contribution,
    customer_orders,
    customer_overview,
    customer_performance,
    customer_rfm,
    top_customers,
    top_customers_by_orders,
    top_customers_by_profit,
)
from src.analytics.input import AnalyticsDataError


def _shop() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "order_id": ["O1", "O1", "O2", "O3", "O4", "O5", "O5"],
            "customer_id": ["C1", "C1", "C1", "C2", None, "C1", "C2"],
            "customer_name": ["Ada", "Ada", "Ada", "Ben", None, "Ada", "Ben"],
            "order_date": pd.to_datetime(
                ["2026-01-01", "2026-01-01", "2026-02-01", "2026-02-15", "2026-02-20", "2026-03-01", "2026-03-01"]
            ),
            "sales": [10.0, 5.0, 20.0, 100.0, 7.0, 50.0, 50.0],
            "profit": [4.0, 1.0, 2.0, 10.0, 1.0, 5.0, 5.0],
            "quantity": [1, 1, 2, 1, 1, 1, 1],
        }
    )


def _population(specs: list[tuple[str, int, float, str]]) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for customer, orders, sales, latest in specs:
        for index in range(orders):
            rows.append(
                {
                    "order_id": f"{customer}-{index}",
                    "customer_id": customer,
                    "order_date": pd.Timestamp(latest) if index == 0 else pd.Timestamp("2026-01-01"),
                    "sales": sales if index == 0 else 0.0,
                }
            )
    return pd.DataFrame(rows)


def test_overview_counts_customers_orders_and_repeat_behaviour() -> None:
    frame = _shop()
    before = frame.copy()
    overview = customer_overview(frame)
    assert overview.customer_count == 2
    assert overview.sales_total == 242
    assert overview.identified_sales == 135
    assert overview.identified_profit == 17
    assert overview.average_sales_per_customer == pytest.approx(67.5)
    assert overview.average_orders_per_customer == pytest.approx(1.5)
    assert overview.repeat_customer_count == 1
    assert overview.repeat_customer_share == pytest.approx(0.5)
    assert overview.unidentified_line_count == 1
    assert overview.ambiguous_order_count == 1
    assert overview.note is not None
    assert "not treated as one customer" in overview.note
    assert "not assigned" in overview.note
    pd.testing.assert_frame_equal(frame, before)


def test_customer_totals_use_order_grain_and_aggregate_margin() -> None:
    customers = customer_performance(_shop()).table.set_index("customer_id")
    ada = customers.loc["C1"]
    assert ada["customer_name"] == "Ada"
    assert not bool(ada["name_conflict"])
    assert ada["sales"] == 35
    assert ada["profit"] == 7
    assert float(ada["profit_margin"]) == pytest.approx(7 / 35)
    line_mean = ((4 / 10) + (1 / 5) + (2 / 20)) / 3
    assert float(ada["profit_margin"]) != pytest.approx(line_mean)
    assert ada["quantity"] == 4
    assert ada["line_count"] == 3
    assert int(ada["order_count"]) == 2
    assert ada["order_sales"] == 35
    assert ada["average_order_value"] == pytest.approx(17.5)
    assert ada["first_order_date"] == pd.Timestamp("2026-01-01")
    assert ada["latest_order_date"] == pd.Timestamp("2026-02-01")
    assert int(ada["days_since_last_purchase"]) == 29
    assert bool(ada["repeat_customer"])
    assert int(customers.loc["C2", "order_count"]) == 1
    assert customers.loc["C2", "average_order_value"] == 100
    assert not bool(customers.loc["C2", "repeat_customer"])
    assert float(customers.loc["C2", "sales_share"]) == pytest.approx(100 / 242)
    assert float(customers.loc["C2", "cumulative_sales_share"]) == pytest.approx(100 / 242)
    assert float(ada["cumulative_sales_share"]) == pytest.approx(135 / 242)
    assert int(customers.loc["C2", "sales_rank"]) == 1
    assert int(ada["order_rank"]) == 1


def test_orders_are_summed_before_customer_metrics_and_conflicts_stay_open() -> None:
    analysis = customer_orders(_shop())
    orders = analysis.orders.set_index("order_id")
    assert orders.loc["O1", "sales"] == 15
    assert orders.loc["O1", "line_count"] == 2
    assert orders.loc["O1", "customer_id"] == "C1"
    assert "O5" not in orders.index
    assert "O4" not in orders.index
    conflicts = ambiguous_orders(_shop())
    assert set(conflicts["order_id"]) == {"O5"}
    assert set(conflicts["customer_id"]) == {"C1", "C2"}
    assert analysis.ambiguous_orders["sales"].sum() == 100
    mixed = pd.DataFrame(
        {
            "order_id": ["O1", "O1", "O2"],
            "customer_id": ["C1", None, None],
            "order_date": pd.to_datetime(["2026-01-01", "2026-01-01", "2026-01-02"]),
            "sales": [4.0, 6.0, 3.0],
        }
    )
    assert ambiguous_orders(mixed).empty
    assigned = customer_orders(mixed)
    assert list(assigned.orders["customer_id"]) == ["C1"]
    assert assigned.orders.loc[0, "sales"] == 10
    assert assigned.orders.loc[0, "line_count"] == 2
    assert assigned.customers.loc[0, "order_count"] == 1
    assert assigned.customers.loc[0, "order_sales"] == 10
    assert customer_performance(mixed).table.loc[0, "sales"] == 10


def test_rankings_follow_sales_profit_and_order_frequency() -> None:
    frame = _shop()
    assert list(top_customers(frame, limit=1)["customer_id"]) == ["C2"]
    assert list(top_customers_by_profit(frame, limit=1)["customer_id"]) == ["C2"]
    assert list(top_customers_by_orders(frame, limit=1)["customer_id"]) == ["C1"]
    assert list(customer_contribution(frame).table["customer_id"]) == ["C2", "C1"]
    with pytest.raises(AnalyticsDataError) as caught:
        top_customers(frame, limit=0)
    assert caught.value.code == "invalid_input"


def test_reference_date_and_rfm_scores_for_a_five_customer_population() -> None:
    frame = _population(
        [
            ("A", 10, 100.0, "2026-01-10"),
            ("B", 2, 20.0, "2026-01-09"),
            ("C", 8, 80.0, "2026-01-06"),
            ("D", 4, 60.0, "2026-01-07"),
            ("E", 6, 40.0, "2026-01-08"),
        ]
    )
    result = customer_rfm(frame)
    assert result.reference_date == pd.Timestamp("2026-01-11")
    assert result.reference_source == "latest_order_date"
    assert result.reference_date != pd.Timestamp("2026-12-06")
    assert "one day after the latest order date" in result.note
    assert "heuristics" in result.note
    scored = result.table.set_index("customer_id")
    assert int(scored.loc["A", "recency_days"]) == 1
    assert int(scored.loc["C", "recency_days"]) == 5
    assert int(scored.loc["A", "frequency"]) == 10
    assert scored.loc["A", "monetary"] == 100
    assert int(scored.loc["A", "recency_score"]) == 5
    assert int(scored.loc["A", "frequency_score"]) == 5
    assert int(scored.loc["A", "monetary_score"]) == 5
    assert scored.loc["A", "segment"] == "Champions"
    assert scored.loc["B", "segment"] == "Recent Customers"
    assert scored.loc["C", "segment"] == "At Risk"
    assert scored.loc["D", "segment"] == "Hibernating"
    assert scored.loc["E", "segment"] == "Other Customers"
    explicit = customer_rfm(frame, reference_date="2026-02-01")
    assert explicit.reference_date == pd.Timestamp("2026-02-01")
    assert explicit.reference_source == "caller"
    assert int(explicit.table.set_index("customer_id").loc["A", "recency_days"]) == 22


def test_segment_rules_are_applied_in_order() -> None:
    assert assign_customer_segment(5, 5, 5) == "Champions"
    assert assign_customer_segment(3, 5, 4) == "Loyal Customers"
    assert assign_customer_segment(5, 2, 2) == "Potential Loyalists"
    assert assign_customer_segment(4, 1, 5) == "Recent Customers"
    assert assign_customer_segment(2, 4, 4) == "At Risk"
    assert assign_customer_segment(1, 2, 5) == "Hibernating"
    assert assign_customer_segment(3, 3, 3) == "Other Customers"
    assert assign_customer_segment(pd.NA, 5, 5) == "Other Customers"


def test_small_populations_and_tied_values_do_not_receive_misleading_scores() -> None:
    small = _population(
        [
            ("A", 2, 10.0, "2026-01-04"),
            ("B", 1, 20.0, "2026-01-03"),
            ("C", 3, 30.0, "2026-01-02"),
            ("D", 4, 40.0, "2026-01-01"),
        ]
    )
    small_result = customer_rfm(small)
    assert small_result.table["recency_score"].isna().all()
    assert small_result.table["frequency_score"].isna().all()
    assert small_result.table["monetary_score"].isna().all()
    assert set(small_result.table["segment"]) == {"Other Customers"}
    assert "fewer than five customers" in small_result.note

    tied = _population(
        [
            ("A", 1, 10.0, "2026-01-05"),
            ("B", 1, 20.0, "2026-01-04"),
            ("C", 1, 30.0, "2026-01-03"),
            ("D", 1, 40.0, "2026-01-02"),
            ("E", 10, 50.0, "2026-01-01"),
        ]
    )
    frequency = customer_rfm(tied).table.set_index("customer_id")["frequency_score"]
    assert int(frequency.loc["A"]) == int(frequency.loc["B"]) == int(frequency.loc["C"]) == int(frequency.loc["D"]) == 3
    assert int(frequency.loc["E"]) == 5

    flat = _population(
        [
            ("A", 1, 10.0, "2026-01-05"),
            ("B", 2, 10.0, "2026-01-04"),
            ("C", 3, 10.0, "2026-01-03"),
            ("D", 4, 10.0, "2026-01-02"),
            ("E", 5, 10.0, "2026-01-01"),
        ]
    )
    flat_result = customer_rfm(flat)
    assert flat_result.table["monetary_score"].isna().all()
    assert flat_result.table["frequency_score"].notna().all()
    assert set(flat_result.table["segment"]) == {"Other Customers"}
    assert "Monetary scores were not assigned because the values do not vary." in flat_result.note


def test_missing_optional_fields_zero_sales_and_lines_without_an_order() -> None:
    bare = pd.DataFrame(
        {
            "customer_id": ["C1", "C1", None, None],
            "order_date": pd.to_datetime(["2026-01-01", "2026-01-02", "2026-01-03", "2026-01-04"]),
            "sales": [4.0, 6.0, 1.0, 1.0],
        }
    )
    overview = customer_overview(bare)
    assert overview.customer_count == 1
    assert overview.identified_sales == 10
    assert overview.average_orders_per_customer is None
    assert overview.repeat_customer_count is None
    assert overview.unidentified_line_count == 2
    assert "order_id" in (overview.note or "")
    performance = customer_performance(bare).table.iloc[0]
    assert performance["sales"] == 10
    assert performance["line_count"] == 2
    assert pd.isna(performance["order_count"])
    assert "profit" not in customer_performance(bare).table.columns
    with pytest.raises(AnalyticsDataError) as missing_orders:
        customer_orders(bare)
    assert missing_orders.value.code == "missing_field"
    with pytest.raises(AnalyticsDataError):
        customer_rfm(bare)
    with pytest.raises(AnalyticsDataError):
        top_customers_by_profit(bare)

    extra = pd.DataFrame(
        {
            "order_id": ["O1", None],
            "customer_id": ["C1", "C1"],
            "order_date": pd.to_datetime(["2026-01-01", "2026-01-02"]),
            "sales": [10.0, 3.0],
        }
    )
    row = customer_performance(extra).table.iloc[0]
    assert row["sales"] == 13
    assert row["order_sales"] == 10
    assert int(row["order_count"]) == 1
    assert row["average_order_value"] == 10
    assert row["latest_order_date"] == pd.Timestamp("2026-01-01")

    zeros = pd.DataFrame(
        {
            "order_id": ["O1", "O2"],
            "customer_id": ["C1", "C2"],
            "order_date": pd.to_datetime(["2026-01-01", "2026-01-02"]),
            "sales": [0.0, 0.0],
            "profit": [1.0, -1.0],
        }
    )
    zero_result = customer_performance(zeros)
    assert zero_result.note is not None
    assert "total sales are zero" in zero_result.note
    assert "total profit is zero" in zero_result.note
    assert zero_result.table["sales_share"].isna().all()
    assert zero_result.table["profit_share"].isna().all()
    assert zero_result.table["average_order_value"].eq(0).all()

    blank = pd.DataFrame(
        {
            "customer_id": [None, None],
            "order_id": ["O1", "O2"],
            "order_date": pd.to_datetime(["2026-01-01", "2026-01-02"]),
            "sales": [3.0, 4.0],
        }
    )
    assert customer_overview(blank).customer_count == 0
    assert customer_performance(blank).table.empty


def test_conflicting_names_and_required_fields() -> None:
    frame = pd.DataFrame(
        {
            "order_id": ["O1", "O2"],
            "customer_id": ["C1", "C1"],
            "customer_name": ["Ada", "Adelaide"],
            "order_date": pd.to_datetime(["2026-01-01", "2026-02-01"]),
            "sales": [5.0, 7.0],
        }
    )
    row = customer_performance(frame).table.iloc[0]
    assert pd.isna(row["customer_name"])
    assert bool(row["name_conflict"])
    assert row["sales"] == 12
    with pytest.raises(AnalyticsDataError) as missing:
        customer_overview(pd.DataFrame({"Customer ID": ["C1"], "Order Date": pd.to_datetime(["2026-01-01"]), "Sales": [5.0]}))
    assert missing.value.code == "missing_field"


def test_product_capability_accepts_product_id_with_sales() -> None:
    frame = pd.DataFrame({"sales": [5.0], "product_id": ["P1"]})
    assert "product" in available_capability_names(frame)
    assert "product" in available_capability_names(pd.DataFrame({"sales": [5.0], "category": ["Grocery"]}))


def test_customer_calls_leave_the_input_unchanged() -> None:
    frame = _shop()
    before = frame.copy()
    customer_overview(frame)
    customer_performance(frame)
    customer_contribution(frame)
    customer_orders(frame)
    ambiguous_orders(frame)
    top_customers(frame)
    top_customers_by_profit(frame)
    top_customers_by_orders(frame)
    customer_rfm(frame)
    assign_customer_segment(5, 4, 4)
    pd.testing.assert_frame_equal(frame, before)
