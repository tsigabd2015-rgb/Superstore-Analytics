"""Customer prediction section of the Predictive Analytics page."""

from __future__ import annotations

import hashlib
from io import BytesIO
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from dashboard.customer_prediction_data import (
    build_customer_predictions,
    comparison_table,
    customer_cache_key,
    load_customer_predictions,
    present_future_sales,
    present_purchase,
)
from dashboard.predictive_data import build_forecast, format_metric
from dashboard.product_demand_data import build_product_catalog
from dashboard.state import ActiveDataset
from src.analytics.capabilities import detect_capabilities
from src.data.schema import suggest_column_mapping, validate_upload
from src.predictive.customer_models import predict_customer_purchase, predict_future_customer_value
from src.predictive.forecasting import forecast_monthly_sales
from src.predictive.product_demand import forecast_product_demand

APP = Path(__file__).resolve().parents[1] / "dashboard" / "legacy_pages" / "predictive.py"


def _orders(end: str = "2024-10-10") -> pd.DataFrame:
    dates = pd.date_range("2024-01-10", end, freq=pd.offsets.DateOffset(months=1))
    rows: list[dict[str, object]] = []
    for stamp in dates:
        rows.append(_row("A", stamp, 10.0, "Secret A"))
    rows.append(_row("B", dates[0], 4.0, "Secret B"))
    return pd.DataFrame(rows)


def _row(customer_id: str, stamp: pd.Timestamp, sales: float, name: str) -> dict[str, object]:
    return {
        "order_id": f"{customer_id}-{stamp.date()}",
        "order_date": stamp,
        "customer_id": customer_id,
        "customer_name": name,
        "sales": sales,
        "quantity": 1.0,
        "product_id": customer_id,
        "product_name": "Chair",
        "segment": "Consumer",
    }


def test_adapter_calls_both_engines_with_the_same_settings() -> None:
    frame = _orders()
    before = frame.copy()
    settings = dict(observation_days=30, horizon_days=30, min_history_days=0, min_prior_orders=1, min_train_snapshots=1)
    run = build_customer_predictions(frame, **settings)
    purchase = predict_customer_purchase(frame, **settings)
    value = predict_future_customer_value(frame, **settings)
    pd.testing.assert_frame_equal(frame, before)
    assert run.status == "ready"
    assert run.purchase is not None and run.value is not None
    assert run.purchase.selected_model == purchase.selected_model
    assert run.value.selected_model == value.selected_model
    assert run.purchase.configuration == run.value.configuration
    assert list(run.purchase.predictions["customer_id"]) == list(purchase.predictions["customer_id"])
    assert list(run.purchase.predictions["predicted_purchase_probability"]) == pytest.approx(
        list(purchase.predictions["predicted_purchase_probability"])
    )
    assert list(run.value.predictions["predicted_future_sales"]) == pytest.approx(
        list(value.predictions["predicted_future_sales"])
    )
    shown = present_purchase(run)
    if purchase.status == "prediction":
        assert shown.decision_threshold is not None
        assert list(shown.threshold_table.columns)[:2] == ["Threshold", "Precision"]
        assert "Lift" in shown.ranking_table.columns
    parsed = pd.read_csv(pd.io.common.StringIO(shown.csv))
    assert list(parsed.columns) == [
        "Customer ID",
        "Observation date",
        "Purchase probability",
        "Predicted purchase class",
        "Prediction horizon (days)",
    ]
    assert "Secret" not in shown.csv
    assert "customer_name" not in shown.csv
    shown.csv.encode("utf-8")
    assert parsed["Purchase probability"].tolist() == pytest.approx(
        list(purchase.predictions.sort_values(["predicted_purchase_probability", "customer_id"], ascending=[False, True])["predicted_purchase_probability"])
    )
    sales = present_future_sales(run, frame)
    if value.status == "prediction":
        assert "Group" in sales.group_table.columns
        assert sales.two_stage_note
    sales_csv = pd.read_csv(pd.io.common.StringIO(sales.csv))
    assert "Predicted future sales" in sales_csv.columns
    assert "Secret" not in sales.csv
    assert sales.segment_labels == ("Consumer",)
    assert sales.holdout_mape is None or format_metric(sales.holdout_mape, "rate") != "0.00%"


def test_cache_changes_with_dataset_and_settings_and_subset() -> None:
    frame = _orders()
    cache: dict[str, object] = {}
    first = load_customer_predictions(cache, "one", frame, 30, 30, "month", 0, 1, 1)
    assert load_customer_predictions(cache, "one", frame, 30, 30, "month", 0, 1, 1) is first
    assert load_customer_predictions(cache, "two", frame, 30, 30, "month", 0, 1, 1) is not first
    assert load_customer_predictions(cache, "one", frame, 60, 30, "month", 0, 1, 1) is not first
    assert load_customer_predictions(cache, "one", frame, 30, 60, "month", 0, 1, 1) is not first
    assert load_customer_predictions(cache, "one", frame, 30, 30, "week", 0, 1, 1).status == "error"
    assert load_customer_predictions(cache, "one", frame, 30, 30, "month", 10, 1, 1) is not first
    assert load_customer_predictions(cache, "one", frame, 30, 30, "month", 0, 2, 1) is not first
    assert load_customer_predictions(cache, "one", frame, 30, 30, "month", 0, 1, 2) is not first
    subset = load_customer_predictions(cache, "one", frame, 30, 30, "month", 0, 1, 1, customer_ids=("B",))
    assert subset is not first
    assert subset.purchase is not None
    assert subset.purchase.quality.modelled_customers == 1
    assert subset.purchase.quality.identified_customers == 2
    assert set(subset.purchase.predictions["customer_id"]) <= {"B"}
    assert set(first.purchase.predictions["customer_id"]) == {"A", "B"}
    focused = present_purchase(first, customer_id="B", predicted_class="All")
    assert list(pd.read_csv(pd.io.common.StringIO(focused.csv))["Customer ID"]) == ["B"]
    assert customer_cache_key("one", 30, 30, "month", 0, 1, 1, ("B",)) in cache


def test_insufficient_history_and_one_class_do_not_invent_scores() -> None:
    short = pd.DataFrame([_row("A", pd.Timestamp("2024-01-10"), 5.0, "Secret")])
    missing = build_customer_predictions(short)
    assert missing.purchase is not None
    assert missing.purchase.status == "insufficient_history"
    assert missing.purchase.predictions.empty
    assert present_purchase(missing).table.empty
    single = pd.DataFrame(
        [
            _row("A", pd.Timestamp("2024-01-15"), 5.0, "Secret"),
            _row("A", pd.Timestamp("2024-10-15"), 9.0, "Secret"),
            _row("A", pd.Timestamp("2024-10-31"), 1.0, "Secret"),
        ]
    )
    one_class = build_customer_predictions(single, observation_days=30, horizon_days=28, min_train_snapshots=1)
    assert one_class.purchase is not None
    assert one_class.purchase.status == "single_class"
    view = present_purchase(one_class)
    assert view.table.empty
    assert view.holdout_f1 is None
    assert format_metric(view.holdout_roc_auc, "score") == "N/A"
    table = comparison_table(one_class.purchase.comparison, one_class.purchase.selected_model)
    if not table.empty:
        assert "N/A" in set(table["Validation score"])
    assert "Secret" not in view.csv


def test_sales_and_product_forecasts_stay_on_their_engines() -> None:
    frame = pd.DataFrame(
        {
            "order_date": pd.date_range("2024-01-01", periods=8, freq="MS"),
            "sales": [1, 2, 3, 4, 5, 6, 7, 8],
            "quantity": 1.0,
            "product_id": "A",
            "product_name": "Chair",
        }
    )
    sales = build_forecast(frame, horizon=1, season_length=1, fill_missing=False)
    engine = forecast_monthly_sales(frame, horizon=1, season_length=1, min_train=1, fill_missing=False)
    assert sales.selected_model == engine.selected_model
    catalog = build_product_catalog(frame, horizon=1, season_length=1, min_train=3)
    demand = forecast_product_demand(frame, horizon=1, season_length=1, min_train=3)
    assert catalog.forecasted == demand.forecast_product_count


def test_page_shows_customer_predictions_beside_the_existing_forecasts() -> None:
    lines = ["Order Date,Sales,Quantity,Product ID,Product Name,Customer ID,Customer Name"]
    for stamp in pd.date_range("2024-01-10", "2024-10-10", freq=pd.offsets.DateOffset(months=1)):
        lines.append(f"{stamp:%Y-%m-%d},10,1,A,Chair,A,Secret A")
    lines.append("2024-01-10,4,1,B,Desk,B,Secret B")
    app = AppTest.from_file(str(APP), default_timeout=120)
    app.run()
    assert _visible(app, "Monthly sales forecasting uses that canonical table")
    assert not _visible(app, "Customer purchase prediction")
    _upload(app, "\n".join(lines).encode())
    assert not app.exception
    assert _visible(app, "Customer purchase prediction")
    assert _visible(app, "Predicted future customer sales")
    assert _visible(app, "0.513")
    assert not _visible(app, "Secret")
    dataset_id = app.session_state["active_dataset"].dataset_id
    default_key = customer_cache_key(dataset_id, 180, 90, "month", 0, 1, 3, None)
    assert default_key in app.session_state["analytics_cache"]
    next(box for box in app.number_input if box.label == "Observation window (days)").set_value(30)
    next(box for box in app.number_input if box.label == "Prediction horizon (days)").set_value(30)
    next(box for box in app.number_input if box.label == "Minimum training snapshot dates").set_value(1)
    app.run()
    assert not app.exception
    assert _metric(app, "Customers assessed") == "2"
    assert _metric(app, "Customers receiving predictions") == "2"
    assert _visible(app, "not a confirmed purchase")
    assert _visible(app, "not lifetime value")
    assert _visible(app, "Expected future sales")
    assert _visible(app, "Reliability status:")
    assert _metric(app, "Decision threshold") is not None
    purchase = next(button for button in app.download_button if button.label == "Download purchase predictions")
    sales = next(button for button in app.download_button if button.label == "Download future sales predictions")
    assert purchase.proto.url
    assert sales.proto.url
    changed = customer_cache_key(dataset_id, 30, 30, "month", 0, 1, 1, None)
    assert app.session_state["analytics_cache"][changed] is not app.session_state["analytics_cache"][default_key]
    assert f"{float(app.session_state['active_dataset'].frame['sales'].sum()):.2f}" == "104.00"
    app.run()
    assert not app.exception
    assert app.session_state["analytics_cache"][changed] is not None
    assert _metric(app, "Total historical sales") == "104.00"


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
