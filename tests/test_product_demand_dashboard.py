"""Product demand section of the Predictive Analytics page."""

from __future__ import annotations

import hashlib
from io import BytesIO
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from dashboard.product_demand_data import (
    build_product_catalog,
    load_product_catalog,
    present_product_selection,
    product_cache_key,
)
from dashboard.predictive_data import format_metric
from dashboard.state import ActiveDataset
from src.analytics.capabilities import detect_capabilities
from src.data.schema import suggest_column_mapping, validate_upload
from src.predictive.product_demand import forecast_product_demand

APP = Path(__file__).resolve().parents[1] / "dashboard" / "legacy_pages" / "predictive.py"


def _months(count: int, product_id: str, name: str, category: str = "Furniture", sub: str = "Chairs") -> pd.DataFrame:
    return pd.DataFrame(
        {
            "order_date": pd.date_range("2024-01-01", periods=count, freq="MS"),
            "sales": 2.0,
            "quantity": 3.0,
            "product_id": product_id,
            "product_name": name,
            "category": category,
            "sub_category": sub,
        }
    )


def test_catalog_counts_and_forecasts_match_the_engine() -> None:
    frame = pd.concat([_months(8, "A", "Chair"), _months(2, "B", "Desk", "Office", "Tables")], ignore_index=True)
    before = frame.copy()
    engine = forecast_product_demand(frame, horizon=1, season_length=12, min_train=3)
    catalog = build_product_catalog(frame, horizon=1, season_length=12, min_train=3)
    pd.testing.assert_frame_equal(frame, before)
    assert catalog.identified == 2
    assert catalog.forecasted == engine.forecast_product_count
    assert catalog.eligible == 1
    assert catalog.insufficient_history == 1
    focus = present_product_selection(catalog)
    assert focus.future_periods == tuple(engine.forecasts["forecast_month"].astype(str))
    assert focus.future_quantity == pytest.approx(tuple(engine.forecasts["predicted_quantity"]))
    assert focus.selected_model == engine.selections[0].selected_model
    assert focus.holdout_wape == pytest.approx(engine.holdouts[0].wape)
    assert len(focus.future_periods) == 1
    parsed = pd.read_csv(pd.io.common.StringIO(focus.forecast_csv))
    assert "Forecast month" in parsed.columns
    assert "2024-01-01" not in set(parsed["Forecast month"])
    focus.forecast_csv.encode("utf-8")
    assert "N/A" in focus.model_table.loc[focus.model_table["Model"].eq("Seasonal naive"), "Mean WAPE"].iloc[0]


def test_no_products_all_products_conflicts_and_missing_months() -> None:
    short = _months(2, "A", "Chair")
    none_ready = build_product_catalog(short, horizon=6, min_train=12)
    assert none_ready.forecasted == 0
    assert none_ready.insufficient_history == 1
    both = pd.concat([_months(8, "A", "Chair"), _months(8, "B", "Desk")], ignore_index=True)
    ready = build_product_catalog(both, horizon=1, min_train=3)
    assert ready.identified == ready.forecasted == 2
    dates = list(pd.date_range("2024-01-01", periods=8, freq="MS"))
    del dates[1]
    gapped = pd.DataFrame(
        {
            "order_date": dates,
            "sales": 1.0,
            "quantity": 1.0,
            "product_id": "A",
            "product_name": "Chair",
        }
    )
    gaps = build_product_catalog(gapped, horizon=1, min_train=2)
    assert gaps.missing_periods == 1
    assert gaps.forecasted == 0
    conflict = pd.DataFrame(
        {
            "order_date": list(pd.date_range("2024-01-01", periods=4, freq="MS")) * 2,
            "sales": 1.0,
            "quantity": 1.0,
            "product_id": ["P1"] * 8,
            "product_name": ["Chair"] * 4 + ["Stool"] * 4,
        }
    )
    conflicts = build_product_catalog(conflict, horizon=1, min_train=2)
    assert conflicts.conflicts == 1
    assert conflicts.forecasted == 0
    named = pd.DataFrame(
        {
            "order_date": pd.date_range("2024-01-01", periods=6, freq="MS"),
            "sales": 1.0,
            "quantity": 1.0,
            "product_name": "Lamp",
        }
    )
    name_only = build_product_catalog(named, horizon=1, season_length=2, min_train=3)
    assert name_only.identified == 1
    assert name_only.result is not None
    assert name_only.result.eligibility[0].product_id is None


def test_selection_filters_without_a_second_forecast_or_a_changed_catalog() -> None:
    frame = pd.concat(
        [_months(8, "A", "Chair", "Furniture", "Chairs"), _months(8, "B", "Desk", "Office", "Tables")],
        ignore_index=True,
    )
    cache: dict[str, object] = {}
    first = load_product_catalog(cache, "one", frame, 1, 12, 3, False)
    assert load_product_catalog(cache, "one", frame, 1, 12, 3, False) is first
    assert load_product_catalog(cache, "two", frame, 1, 12, 3, False) is not first
    assert load_product_catalog(cache, "one", frame, 3, 12, 3, False) is not first
    assert load_product_catalog(cache, "one", frame, 1, 6, 3, False) is not first
    assert load_product_catalog(cache, "one", frame, 1, 12, 4, False) is not first
    assert load_product_catalog(cache, "one", frame, 1, 12, 3, True) is not first
    by_id = present_product_selection(first, product_id="B")
    assert by_id.product_id == "B"
    assert list(by_id.forecast_table["Product ID"]) == ["B"]
    by_name = present_product_selection(first, product_name="Chair")
    assert by_name.product_name == "Chair"
    by_category = present_product_selection(first, category="Office", sub_category="Tables")
    assert by_category.product_id == "B"
    missing = present_product_selection(first, product_id="Missing")
    assert missing.matched == 0
    assert missing.forecast_table.empty
    assert first.identified == 2
    assert product_cache_key("one", 1, 12, 3, False) in cache


def test_page_shows_product_demand_beside_monthly_sales() -> None:
    rows = ["Order Date,Sales,Quantity,Product ID,Product Name,Category,Sub-Category"]
    for stamp in pd.date_range("2024-01-01", periods=8, freq="MS"):
        rows.append(f"{stamp:%Y-%m-%d},2,3,A,Chair,Furniture,Chairs")
        rows.append(f"{stamp:%Y-%m-%d},2,4,B,Desk,Office,Tables")
    app = AppTest.from_file(str(APP), default_timeout=90)
    app.run()
    assert _visible(app, "Monthly sales forecasting uses that canonical table")
    _upload(app, "\n".join(rows).encode())
    assert not app.exception
    assert _visible(app, "Product Demand Forecasting")
    assert _metric(app, "Total historical sales") == "32.00"
    assert _metric(app, "Identified products") == "2"
    assert _metric(app, "Products forecasted") == "0"
    before = app.session_state["active_dataset"].frame.copy()
    key = product_cache_key(app.session_state["active_dataset"].dataset_id, 6, 12, 12, False)
    cached = app.session_state["analytics_cache"][key]
    next(box for box in app.number_input if box.label == "Product forecast horizon (months)").set_value(1).run()
    next(box for box in app.number_input if box.label == "Minimum training months").set_value(3).run()
    assert not app.exception
    assert _metric(app, "Products forecasted") == "2"
    assert _visible(app, "was not used to select the model")
    assert any(button.label == "Download product forecasts" for button in app.download_button)
    forecast_button = next(button for button in app.download_button if button.label == "Download product forecasts")
    assert forecast_button.proto.url
    next(box for box in app.text_input if box.label == "Product ID").set_value("B").run()
    assert not app.exception
    assert _visible(app, "B")
    assert app.session_state["analytics_cache"][key] is cached
    changed = product_cache_key(app.session_state["active_dataset"].dataset_id, 1, 12, 3, False)
    assert changed in app.session_state["analytics_cache"]
    assert app.session_state["analytics_cache"][changed] is not cached
    pd.testing.assert_frame_equal(app.session_state["active_dataset"].frame, before)
    assert f"{float(app.session_state['active_dataset'].frame['sales'].sum()):.2f}" == "32.00"
    app.run()
    assert app.session_state["analytics_cache"][changed] is not None
    assert not app.exception
    holdout = _metric(app, "Product holdout WAPE")
    catalog = app.session_state["analytics_cache"][changed]
    focus = present_product_selection(catalog, product_id="B")
    assert holdout == format_metric(focus.holdout_wape, "rate")


def _upload(app: AppTest, payload: bytes) -> None:
    raw = pd.read_csv(BytesIO(payload), dtype=str)
    suggestion = suggest_column_mapping(list(raw.columns))
    mapping = {item.source_column: item.canonical_field for item in suggestion.accepted}
    validation = validate_upload(raw, mapping)
    assert validation.ok and validation.canonical_frame is not None
    frame = validation.canonical_frame
    app.session_state["active_dataset"] = ActiveDataset(
        dataset_id=hashlib.sha256(payload).hexdigest(),
        source_name="orders.csv",
        row_count=len(frame),
        column_count=len(frame.columns),
        columns=tuple(str(name) for name in frame.columns),
        frame=frame,
        capabilities=detect_capabilities(frame),
    )
    app.session_state["analytics_cache"] = {}
    app.run()


def _metric(app: AppTest, label: str) -> str:
    found = {metric.label: str(metric.value) for metric in app.metric}
    assert label in found, found
    return found[label]


def _visible(app: AppTest, text: str) -> bool:
    chunks = [str(item.value) for item in app.markdown]
    chunks.extend(str(item.value) for item in app.info)
    chunks.extend(str(item.value) for item in app.caption)
    chunks.extend(str(item.value) for item in app.warning)
    chunks.extend(str(item.value) for item in app.error)
    return any(text in chunk for chunk in chunks)
