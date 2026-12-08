"""Capability checks use usable values, not column names alone."""

from __future__ import annotations

import pandas as pd

from src.predictive.capabilities import available_predictive_names, detect_predictive_capabilities

def test_predictive_modules_do_not_reference_streamlit() -> None:
    from pathlib import Path

    root = Path(__file__).resolve().parents[2] / "src" / "predictive"
    sources = [path.read_text(encoding="utf-8").lower() for path in root.glob("*.py")]
    assert sources
    assert all("streamlit" not in source for source in sources)


def _frame(**columns: object) -> pd.DataFrame:
    return pd.DataFrame(columns)


def test_complete_table_enables_every_task_without_promising_accuracy() -> None:
    frame = _frame(
        order_date=pd.to_datetime(["2026-01-01"]),
        sales=[10.0],
        quantity=[2.0],
        profit=[1.0],
        customer_id=["C1"],
        product_id=["P1"],
        product_name=["Tea"],
    )
    found = {item.name: item for item in detect_predictive_capabilities(frame)}
    assert available_predictive_names(frame) == (
        "sales_forecasting",
        "product_demand_forecasting",
        "customer_purchase_prediction",
        "customer_value_analysis",
        "profitability_prediction",
    )
    assert found["sales_forecasting"].missing_fields == ()
    assert "category" not in found["sales_forecasting"].optional_fields_available
    assert "does not mean the history is long enough" in found["sales_forecasting"].message
    assert "purchase probability" not in found["customer_purchase_prediction"].message
    assert "lifetime value" not in found["customer_value_analysis"].message


def test_missing_optional_fields_leave_the_sales_task_available() -> None:
    frame = _frame(order_date=pd.to_datetime(["2026-01-01"]), sales=[5.0])
    found = {item.name: item for item in detect_predictive_capabilities(frame)}
    assert found["sales_forecasting"].available
    assert found["sales_forecasting"].optional_fields_available == ()
    assert not found["product_demand_forecasting"].available
    assert not found["customer_purchase_prediction"].available
    assert not found["profitability_prediction"].available


def test_missing_required_fields_are_named() -> None:
    frame = _frame(sales=[5.0])
    sales = next(item for item in detect_predictive_capabilities(frame) if item.name == "sales_forecasting")
    assert not sales.available
    assert sales.missing_fields == ("order_date",)
    assert "order_date is not in the table" in sales.message


def test_all_null_columns_are_not_usable() -> None:
    frame = _frame(
        order_date=pd.to_datetime([None, None]),
        sales=[None, None],
        quantity=[None, None],
        customer_id=[None, None],
        product_id=[None, None],
        product_name=[None, ""],
        profit=[None, None],
    )
    assert available_predictive_names(frame) == ()
    sales = next(item for item in detect_predictive_capabilities(frame) if item.name == "sales_forecasting")
    assert "no usable values" in sales.message
    assert "order_date" in sales.missing_fields
    assert "sales" in sales.missing_fields


def test_product_name_can_satisfy_demand_when_the_id_is_empty() -> None:
    frame = _frame(
        order_date=pd.to_datetime(["2026-01-01"]),
        quantity=[1.0],
        product_id=[None],
        product_name=["Chair"],
    )
    demand = next(item for item in detect_predictive_capabilities(frame) if item.name == "product_demand_forecasting")
    assert demand.available
    assert demand.missing_fields == ()
    assert "product_name" in demand.optional_fields_available


def test_wrong_types_and_blank_identifiers_are_unavailable() -> None:
    frame = _frame(order_date=["2026-01-01"], sales=["10"], customer_id=["  "], profit=[1.0])
    found = {item.name: item for item in detect_predictive_capabilities(frame)}
    assert not found["sales_forecasting"].available
    assert "not a datetime" in found["sales_forecasting"].message
    assert "not a numeric measure" in found["sales_forecasting"].message
    assert not found["customer_purchase_prediction"].available


def test_cost_does_not_replace_profit() -> None:
    frame = _frame(order_date=pd.to_datetime(["2026-01-01"]), sales=[5.0], cost=[2.0])
    profit = next(item for item in detect_predictive_capabilities(frame) if item.name == "profitability_prediction")
    assert not profit.available
    assert "not used as profit" in profit.message
    assert "cost" in profit.optional_fields_available


def test_a_zero_sale_is_a_usable_value_and_the_input_is_unchanged() -> None:
    frame = _frame(order_date=pd.to_datetime(["2026-01-01"]), sales=[0.0])
    before = frame.copy()
    assert "sales_forecasting" in available_predictive_names(frame)
    pd.testing.assert_frame_equal(frame, before)
