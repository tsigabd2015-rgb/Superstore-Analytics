"""Explanatory readings use the filtered rows and withhold thin comparisons."""

from __future__ import annotations

from tests.optional_sample import optional_cleaned_sample
from datetime import date

import pandas as pd

from dashboard.discount_data import build_discounts
from dashboard.overview_data import build_overview
from dashboard.product_data import build_products
from src.analytics.explanations import (
    ExplanationThresholds,
    explain_customers,
    explain_discounts,
    explain_overview,
    explain_products,
    explain_regions,
    explain_sales,
    explain_shipping,
)

THRESHOLDS = ExplanationThresholds()


def _frame(rows: list[dict[str, object]]) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    for column in ("order_date", "ship_date"):
        if column in frame.columns:
            frame[column] = pd.to_datetime(frame[column], format="mixed")
    for column in ("sales", "profit", "discount"):
        if column in frame.columns:
            frame[column] = pd.to_numeric(frame[column])
    return frame


def _repeat(row: dict[str, object], count: int) -> list[dict[str, object]]:
    return [dict(row) for _index in range(count)]


def _text(explanation: object) -> str:
    parts = list(explanation.facts) + list(explanation.meanings) + list(explanation.investigations)
    return " ".join(parts)


def test_empty_selection_has_no_reading() -> None:
    explanation = explain_overview(pd.DataFrame())
    assert explanation.empty
    assert explain_products(pd.DataFrame(columns=["sales", "profit"])).empty
    assert explain_discounts(pd.DataFrame(columns=["discount", "sales"])).empty


def test_missing_profit_omits_margin_and_loss() -> None:
    rows = _repeat({"order_date": "2024-01-01", "sales": 10, "category": "Furniture", "region": "West"}, 6)
    explanation = explain_overview(_frame(rows))
    text = _text(explanation)
    assert "Selected sales are" in text
    assert "Profit was not recorded" in text
    assert "margin of" not in text
    assert explanation.investigations == ()


def test_margin_explanation_uses_only_paired_profit_and_sales() -> None:
    rows = _repeat(
        {"order_date": "2024-01-01", "sales": 10, "profit": 2, "category": "Furniture", "region": "West"},
        6,
    )
    frame = _frame(rows)
    expected = (
        "Profit margin is calculated using only lines with both recorded profit and recorded sales. "
        "Lines missing either value remain included in sales totals but are excluded from the margin calculation."
    )
    assert expected in _text(explain_overview(frame))
    assert expected in _text(explain_sales(frame))


def test_zero_sales_do_not_divide_margin() -> None:
    rows = _repeat(
        {"order_date": "2024-01-01", "sales": 0, "profit": 5, "category": "Furniture"},
        6,
    )
    explanation = explain_overview(_frame(rows))
    assert explanation.facts
    assert "margin of" not in _text(explanation)
    assert any("zero" in item.lower() or "undefined" in item.lower() or "Profit was not recorded" in item for item in explanation.meanings)


def test_small_groups_are_not_compared() -> None:
    rows = _repeat({"order_date": "2024-01-01", "sales": 100, "profit": 0, "category": "Furniture"}, 2)
    rows += _repeat({"order_date": "2024-01-01", "sales": 10, "profit": 8, "category": "Office"}, 2)
    explanation = explain_products(_frame(rows))
    assert explanation.investigations == ()
    assert "below the 5-line minimum" in _text(explanation)


def test_negative_profit_products_are_named() -> None:
    rows = _repeat(
        {"order_date": "2024-01-01", "sales": 10, "profit": -2, "product_id": "LOSS", "product_name": "Loss Chair"},
        6,
    )
    rows += _repeat(
        {"order_date": "2024-01-01", "sales": 10, "profit": 4, "product_id": "GAIN", "product_name": "Gain Desk"},
        6,
    )
    explanation = explain_products(_frame(rows))
    assert any("Loss Chair" in item for item in explanation.facts)
    assert any("negative recorded profit" in item for item in explanation.investigations)
    assert "caused" not in " ".join(explanation.investigations)


def test_high_sales_low_margin_category_is_flagged_for_investigation() -> None:
    rows = _repeat({"order_date": "2024-01-01", "sales": 20, "profit": 0, "category": "Furniture"}, 6)
    rows += _repeat({"order_date": "2024-01-01", "sales": 2, "profit": 2, "category": "Office"}, 6)
    explanation = explain_products(_frame(rows))
    assert any("Furniture" in item and "selected sales" in item for item in explanation.facts)
    assert any("Investigate why Furniture" in item for item in explanation.investigations)
    assert "significant" not in _text(explanation).lower()
    assert THRESHOLDS.margin_gap == 0.05
    assert THRESHOLDS.material_sales_share == 0.15


def test_explanations_follow_the_filtered_rows() -> None:
    january = _repeat(
        {"order_date": "2024-01-15", "sales": 20, "profit": 4, "category": "Furniture", "region": "West"},
        6,
    )
    february = _repeat(
        {"order_date": "2024-02-15", "sales": 20, "profit": 1, "category": "Office", "region": "East"},
        6,
    )
    frame = _frame(january + february)
    full = explain_overview(frame)
    january_only = explain_overview(frame.loc[frame["order_date"].eq(pd.Timestamp("2024-01-15"))].copy())
    assert any("Furniture" in item for item in january_only.facts)
    assert not any("Office has the highest category sales" in item for item in january_only.facts)
    assert any("Office" in item for item in full.facts)
    filtered = build_products(frame, date(2024, 2, 1), date(2024, 2, 28), "Office", None, 10, 0.8)
    assert any("$120.00" in item for item in filtered.explanation.facts)
    assert "Furniture" not in _text(filtered.explanation)


def test_discount_segments_and_products_do_not_treat_association_as_a_cause() -> None:
    rows = []
    for index in range(6):
        rows.append(
            {
                "order_date": "2024-01-10",
                "order_id": f"C{index}",
                "product_id": "Chair",
                "product_name": "Chair",
                "segment": "Consumer",
                "discount": 0.5,
                "sales": 20,
                "profit": -1,
            }
        )
        rows.append(
            {
                "order_date": "2024-01-11",
                "order_id": f"K{index}",
                "product_id": "Paper",
                "product_name": "Paper",
                "segment": "Corporate",
                "discount": 0.0,
                "sales": 10,
                "profit": 6,
            }
        )
    rows.append(
        {
            "order_date": "2024-01-12",
            "order_id": "Z",
            "product_id": "Empty",
            "product_name": "Empty",
            "segment": "Consumer",
            "discount": 0.2,
            "sales": 0,
            "profit": 4,
        }
    )
    explanation = explain_discounts(_frame(rows))
    text = _text(explanation)
    assert "Consumer" in text and "Corporate" in text
    assert "unweighted mean" in text
    assert "order lines, not over customers" in text
    assert "Chair" in text
    assert "negative recorded profit" in text
    assert "produced the margin" in text or "produced the profit" in text
    assert "caused" not in " ".join(explanation.investigations)
    missing = explain_discounts(
        _frame(_repeat({"order_date": "2024-01-01", "sales": 10, "discount": 0.1, "segment": "Consumer", "product_id": "Chair"}, 6))
    )
    assert "margin of" not in _text(missing)


def test_discount_comparison_does_not_claim_a_cause() -> None:
    rows = _repeat({"order_date": "2024-01-01", "sales": 10, "profit": 4, "discount": 0}, 6)
    rows += _repeat({"order_date": "2024-01-01", "sales": 10, "profit": -2, "discount": 0.5}, 6)
    explanation = explain_discounts(_frame(rows))
    text = _text(explanation)
    assert "do not show that a discount caused the profit" in text
    assert "caused" not in " ".join(explanation.investigations)
    assert "significant" not in text.lower()
    thin = explain_discounts(_frame(_repeat({"order_date": "2024-01-01", "sales": 10, "profit": -2, "discount": 0.5}, 2)))
    assert thin.investigations == ()


def test_sales_change_needs_two_adequate_periods_and_a_nonzero_base() -> None:
    january = _repeat({"order_date": "2024-01-10", "sales": 10}, 6)
    february = _repeat({"order_date": "2024-02-10", "sales": 20}, 6)
    explanation = explain_sales(_frame(january + february), period="month")
    assert any("2024-02" in item and "higher" in item for item in explanation.facts)
    assert any("does not identify the cause" in item for item in explanation.investigations)
    zero_base = _repeat({"order_date": "2024-01-10", "sales": 0}, 6)
    zero_base += _repeat({"order_date": "2024-02-10", "sales": 20}, 6)
    withheld = explain_sales(_frame(zero_base), period="month")
    assert not any("higher than" in item or "lower than" in item for item in withheld.facts)


def test_sales_comparisons_use_the_filtered_rows_and_skip_zero_sales_margins() -> None:
    rows = _repeat(
        {"order_date": "2024-01-10", "order_id": "W", "sales": 20, "profit": 2, "region": "West", "category": "Furniture", "segment": "Consumer"},
        6,
    )
    rows += _repeat(
        {"order_date": "2024-01-11", "order_id": "E", "sales": 10, "profit": 8, "region": "East", "category": "Office", "segment": "Corporate"},
        6,
    )
    rows.append(
        {"order_date": "2024-01-12", "order_id": "Z", "sales": 0, "profit": 4, "region": "West", "category": "Supplies", "segment": "Home Office"}
    )
    explanation = explain_sales(_frame(rows), period="month")
    text = _text(explanation)
    assert "West" in text
    assert "Furniture" in text
    assert "Consumer" in text
    assert "does not identify a cause" in text
    assert "Supplies" not in " ".join(item for item in explanation.facts if "margin of" in item)
    missing_profit = explain_sales(
        _frame(_repeat({"order_date": "2024-01-10", "sales": 10, "region": "West", "category": "Furniture", "segment": "Consumer"}, 6)),
        period="month",
    )
    assert "margin of" not in _text(missing_profit)


def test_customer_segments_and_regions_use_the_recorded_groups() -> None:
    rows = _repeat(
        {"order_date": "2024-01-01", "order_id": "C", "customer_id": "C1", "sales": 20, "profit": 1, "segment": "Consumer", "region": "West"},
        6,
    )
    rows += _repeat(
        {"order_date": "2024-02-01", "order_id": "K", "customer_id": "K1", "sales": 4, "profit": 3, "segment": "Corporate", "region": "East"},
        6,
    )
    # Give the second customer a second order so repeat purchase can be stated.
    rows.append(
        {"order_date": "2024-03-01", "order_id": "K2", "customer_id": "K1", "sales": 4, "profit": 1, "segment": "Corporate", "region": "East"}
    )
    customers = explain_customers(_frame(rows))
    assert any("Consumer" in item for item in customers.facts)
    assert any("not an RFM label" in item for item in customers.meanings)
    assert any("more than one order" in item for item in customers.facts)
    regions = explain_regions(_frame(rows), level="region")
    assert any("West" in item for item in regions.facts)
    east_only = explain_regions(_frame(rows).loc[lambda current: current["region"].eq("East")].copy(), level="region")
    assert any("East" in item for item in east_only.facts)
    assert not any("West has the highest" in item for item in east_only.facts)


def test_shipping_duration_is_not_described_as_delivery() -> None:
    rows = []
    for index in range(6):
        rows.append(
            {
                "order_id": f"S{index}",
                "order_date": "2024-01-02",
                "ship_date": "2024-01-06",
                "ship_mode": "Standard Class",
                "sales": 10,
                "profit": 2,
            }
        )
    for index in range(6):
        rows.append(
            {
                "order_id": f"F{index}",
                "order_date": "2024-01-02",
                "ship_date": "2024-01-03",
                "ship_mode": "First Class",
                "sales": 8,
                "profit": 1,
            }
        )
    explanation = explain_shipping(_frame(rows))
    text = _text(explanation)
    assert "not a delivery time" in text
    assert "does not measure delivery performance" in text
    assert "Standard Class" in text


def test_concentration_explanation_follows_the_selected_share() -> None:
    sales = (50, 20, 15, 10, 5)
    rows = [
        {"product_id": f"P{index}", "product_name": f"Product {index}", "sales": amount, "profit": 1}
        for index, amount in enumerate(sales, start=1)
    ]
    frame = _frame(rows)
    at_50 = explain_products(frame, thresholds=ExplanationThresholds(concentration_share=0.50))
    at_80 = explain_products(frame, thresholds=ExplanationThresholds(concentration_share=0.80))
    assert any("1 products account for at least 50% of selected sales." in item for item in at_50.facts)
    assert any("3 products account for at least 80% of selected sales." in item for item in at_80.facts)
    assert "50% of selected sales" not in _text(at_80)
    assert any("80% of selected sales" in item for item in explain_products(frame).facts)
    shown_50 = build_products(frame, None, None, None, None, 10, 0.50)
    shown_80 = build_products(frame, None, None, None, None, 10, 0.80)
    assert "1 products account for at least 50% of selected sales." in _text(shown_50.explanation)
    assert shown_50.pareto_note is not None
    assert shown_50.pareto_note.startswith("1 product account for at least 50% of sales.")
    assert "3 products account for at least 80% of selected sales." in _text(shown_80.explanation)
    assert shown_80.pareto_note is not None
    assert shown_80.pareto_note.startswith("3 products account for at least 80% of sales.")


@optional_cleaned_sample
def test_sample_concentration_and_loss_explanations_match_the_product_page() -> None:
    from dashboard.canonical_loader import default_cleaned_path, load_canonical_dataset

    frame = load_canonical_dataset(default_cleaned_path()).frame
    full = build_products(frame, date(2014, 1, 3), date(2017, 12, 30), None, None, 10, 0.80)
    quarter = build_products(frame, date(2017, 1, 1), date(2017, 3, 31), None, None, 10, 0.50)
    assert "414 products account for at least 80% of selected sales." in _text(full.explanation)
    assert full.pareto_note is not None
    assert full.pareto_note.startswith("414 products account for at least 80% of sales.")
    assert "22 products account for at least 50% of selected sales." in _text(quarter.explanation)
    assert quarter.pareto_note is not None
    assert quarter.pareto_note.startswith("22 products account for at least 50% of sales.")
    assert "80% of selected sales" not in _text(quarter.explanation)
    assert "301 product entries have negative recorded profit." in _text(full.explanation)
    assert len(full.loss_table) == 301
    assert {"TEC-MA-10001148", "OFF-BI-10004632"} <= set(full.loss_table["product_id"])


def test_unnamed_loss_products_are_counted_and_labeled_by_product_id() -> None:
    rows = _repeat(
        {"product_id": "TEC-MA-10001148", "product_name": None, "sales": 10, "profit": -4},
        6,
    )
    rows += _repeat(
        {"product_id": "OFF-BI-10004632", "product_name": None, "sales": 8, "profit": -2},
        6,
    )
    rows += _repeat(
        {"product_id": "THIN-1", "product_name": "Thin Chair", "sales": 5, "profit": -1},
        2,
    )
    rows += _repeat(
        {"product_id": "GAIN", "product_name": "Gain Desk", "sales": 10, "profit": 4},
        6,
    )
    text = _text(explain_products(_frame(rows)))
    assert "3 product entries have negative recorded profit." in text
    assert "TEC-MA-10001148" in text
    assert "OFF-BI-10004632" in text
    assert "each from fewer than 5 lines" not in text


def test_existing_overview_sentence_remains_and_explanation_is_attached() -> None:
    frame = _frame(
        [
            {"order_id": "A", "order_date": "2026-01-01 09:00", "sales": 10, "profit": 2, "category": "Furniture", "region": "West"},
            {"order_id": "A", "order_date": "2026-01-10", "sales": 30, "profit": -4, "category": "Furniture", "region": "West"},
            {"order_id": "B", "order_date": "2026-02-01", "sales": 20, "profit": 5, "category": "Office", "region": "East"},
        ]
    )
    model = build_overview(frame, date(2026, 1, 1), date(2026, 2, 1), "month")
    assert "Furniture has the highest category sales at $40.00" in (model.insight or "")
    assert model.explanation.facts
    discounts = build_discounts(frame.assign(discount=0), None, None, None, None)
    assert discounts.explanation.facts or discounts.explanation.meanings
