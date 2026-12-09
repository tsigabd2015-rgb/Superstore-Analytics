"""Customer contribution keeps the selected-date denominator after a segment filter."""

from __future__ import annotations

import io
from datetime import date

import pandas as pd
import pytest

from dashboard.customer_data import CONTRIBUTION_DENOMINATOR_NOTE, build_customers

START = date(2026, 1, 1)
END = date(2026, 6, 30)


def test_unfiltered_contributions_use_every_customer_in_the_dates() -> None:
    frame = _customers()
    model = build_customers(frame, START, END)
    sales = _value(model, "sales")
    assert _share(model, "C-consumer") == pytest.approx(sales["C-consumer"] / sum(sales.values()))
    assert _share(model, "C-corporate") == pytest.approx(sales["C-corporate"] / sum(sales.values()))
    assert _share(model, "C-home") == pytest.approx(sales["C-home"] / sum(sales.values()))
    assert model.sales_contribution is not None
    assert model.sales_contribution.note == CONTRIBUTION_DENOMINATOR_NOTE
    assert any(CONTRIBUTION_DENOMINATOR_NOTE in note for note in model.notes)


def test_consumer_corporate_and_home_office_keep_the_full_denominator() -> None:
    frame = _customers()
    full = build_customers(frame, START, END)
    recorded = {"C-consumer": "Consumer", "C-corporate": "Corporate", "C-home": "Home Office"}
    labels = full.rfm_table.set_index("customer_id")["segment"].astype(str)
    for customer, segment_name in recorded.items():
        assert frame.loc[frame["customer_id"].eq(customer), "segment"].iloc[0] == segment_name
        narrowed = build_customers(frame, START, END, segment=str(labels.loc[customer]))
        assert customer in set(narrowed.contribution_table["customer_id"])
        assert _share(narrowed, customer) == pytest.approx(_share(full, customer))
        assert _profit_share(narrowed, customer) == pytest.approx(_profit_share(full, customer))
        assert _rank(narrowed, customer) == _rank(full, customer)
        assert _score(narrowed, customer) == _score(full, customer)
        assert any(CONTRIBUTION_DENOMINATOR_NOTE in note for note in narrowed.notes)
        exported = pd.read_csv(io.StringIO(narrowed.contribution_csv)).set_index("customer_id")
        assert exported.loc[customer, "sales_share"] == pytest.approx(_share(narrowed, customer))
        assert exported.loc[customer, "profit_share"] == pytest.approx(_profit_share(narrowed, customer))


def test_profit_contribution_follows_the_positive_total_rule() -> None:
    positive = build_customers(_customers(), START, END)
    profit = _value(positive, "profit")
    assert _profit_share(positive, "C-home") == pytest.approx(profit["C-home"] / sum(profit.values()))
    zero = build_customers(_customers(profit=0.0), START, END)
    assert zero.contribution_table["profit_share"].isna().all()
    assert zero.profit_contribution is None
    negative = build_customers(_customers(profit=-20.0), START, END)
    assert negative.contribution_table["profit_share"].isna().all()
    assert any("total profit is negative" in note for note in negative.notes)


def test_date_filter_changes_the_contribution_denominator() -> None:
    frame = _customers()
    full = build_customers(frame, START, END)
    january = build_customers(frame, date(2026, 1, 1), date(2026, 1, 31))
    january_sales = float(january.contribution_table["sales"].sum())
    assert january_sales < float(full.contribution_table["sales"].sum())
    assert _share(january, "C-home") == pytest.approx(30 / january_sales)
    assert _share(january, "C-home") != pytest.approx(_share(full, "C-home"))


def test_empty_dates_do_not_invent_a_contribution() -> None:
    model = build_customers(_customers(), date(2026, 7, 1), date(2026, 7, 31))
    assert any("No order lines fall in the selected dates." in note for note in model.notes)
    assert model.contribution_table.empty
    assert model.sales_contribution is None
    assert model.profit_contribution is None


def _customers(profit: float | None = None) -> pd.DataFrame:
    specs = (
        ("C-consumer", "Consumer", 5, "2026-06-01", 100.0, 40.0),
        ("C-corporate", "Corporate", 4, "2026-04-01", 50.0, 10.0),
        ("C-home", "Home Office", 1, "2026-01-05", 30.0, -5.0),
        ("C4", "Consumer", 2, "2026-02-01", 20.0, 5.0),
        ("C5", "Corporate", 1, "2026-01-20", 10.0, 0.0),
        ("C6", "Home Office", 3, "2026-05-01", 15.0, 8.0),
    )
    rows: list[dict[str, object]] = []
    for customer, segment, orders, latest, sales, recorded_profit in specs:
        for index in range(orders):
            rows.append(
                {
                    "order_id": f"{customer}-{index}",
                    "customer_id": customer,
                    "segment": segment,
                    "order_date": pd.Timestamp(latest) if index == 0 else pd.Timestamp("2026-01-02"),
                    "sales": sales if index == 0 else 1.0,
                    "profit": profit if profit is not None else (recorded_profit if index == 0 else 0.0),
                }
            )
    return pd.DataFrame(rows)


def _value(model, column: str) -> dict[str, float]:
    table = model.contribution_table.set_index("customer_id")
    return {str(customer): float(table.loc[customer, column]) for customer in table.index}


def _share(model, customer: str) -> float:
    return float(model.contribution_table.set_index("customer_id").loc[customer, "sales_share"])


def _profit_share(model, customer: str) -> float:
    return float(model.contribution_table.set_index("customer_id").loc[customer, "profit_share"])


def _rank(model, customer: str) -> float:
    return float(model.contribution_table.set_index("customer_id").loc[customer, "sales_rank"])


def _score(model, customer: str) -> str:
    table = model.rfm_table.set_index("customer_id")
    return str(table.loc[customer, "recency_score"])
