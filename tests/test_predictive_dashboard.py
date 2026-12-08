"""Predictive Analytics page and monthly forecast presentation."""

from __future__ import annotations

import hashlib
from io import BytesIO
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from dashboard.predictive_data import (
    build_forecast,
    comparison_frame,
    forecast_cache_key,
    format_amount,
    format_metric,
    load_forecast,
)
from dashboard.state import ActiveDataset
from src.analytics.capabilities import detect_capabilities
from src.analytics.sales import sales_overview
from src.data.schema import suggest_column_mapping, validate_upload
from src.predictive.forecasting import forecast_monthly_sales

APP = Path(__file__).resolve().parents[1] / "dashboard" / "legacy_pages" / "predictive.py"


def _monthly(count: int, value: float = 4.0, start: str = "2024-01-15") -> pd.DataFrame:
    dates = pd.date_range(start, periods=count, freq="MS")
    return pd.DataFrame({"order_date": dates, "sales": [value] * count})


def _gap() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "order_date": pd.to_datetime(["2024-01-15", "2024-03-15"]),
            "sales": [10.0, 30.0],
        }
    )


def test_regular_history_matches_the_forecasting_engine() -> None:
    frame = _monthly(30, 4.0)
    before = frame.copy()
    engine = forecast_monthly_sales(frame, horizon=6, season_length=12)
    view = build_forecast(frame, horizon=6, season_length=12)
    pd.testing.assert_frame_equal(frame, before)
    assert view.status == "forecast"
    assert view.historical_sales == pytest.approx(sales_overview(frame).sales_total)
    assert view.observed_months == 30
    assert view.selected_model == engine.selected_model
    assert view.future_periods == tuple(engine.future["period"].astype(str))
    assert view.future_sales == tuple(float(value) for value in engine.future["predicted_sales"])
    assert len(view.future_sales) == 6
    assert view.future_periods[0] > view.history_periods[-1]
    assert set(view.future_periods).isdisjoint(view.history_periods)
    assert view.forecast_total == pytest.approx(sum(view.future_sales))
    assert view.holdout is not None and view.holdout.available
    assert "was not used to select" in view.holdout.explanation
    selected = [row for row in view.comparison if row.selected]
    assert len(selected) == 1
    assert selected[0].model == engine.selected_model
    for row, candidate in zip(view.comparison, engine.comparison, strict=True):
        assert row.model == candidate.model
        assert row.mean_wape == candidate.mean_wape
        assert row.eligible == candidate.eligible
        if candidate.metrics is None:
            assert row.pooled_mae is None
        else:
            assert row.pooled_wape == candidate.metrics.wape.value
            assert row.pooled_mae == candidate.metrics.mae.value
            assert row.pooled_rmse == candidate.metrics.rmse.value
    excluded = comparison_frame(view.comparison)
    blocked = excluded.loc[excluded["Selected"].eq("No") & excluded["Note"].ne("")]
    assert not blocked.empty
    assert set(blocked["Pooled MAE"]) == {"N/A"}
    assert "0.00" not in set(blocked["Pooled MAE"])
    parsed = pd.read_csv(pd.io.common.StringIO(view.forecast_csv))
    assert list(parsed.columns) == ["Forecast month", "Predicted sales", "Horizon"]
    assert parsed["Forecast month"].tolist() == list(view.future_periods)
    assert parsed["Predicted sales"].tolist() == pytest.approx(list(view.future_sales))
    assert parsed["Horizon"].tolist() == [1, 2, 3, 4, 5, 6]
    assert view.history_periods[0] not in set(parsed["Forecast month"])
    view.forecast_csv.encode("utf-8")


def test_horizons_and_configuration_errors() -> None:
    frame = _monthly(40)
    for horizon in (1, 3, 6, 12):
        view = build_forecast(frame, horizon=horizon, season_length=12)
        assert len(view.future_sales) == horizon
        assert view.future_periods[0] > view.history_periods[-1]
    short_season = build_forecast(frame, horizon=6, season_length=6)
    assert short_season.season_length == 6
    invalid = build_forecast(frame, horizon=13)
    assert invalid.status == "error"
    assert invalid.error_code == "invalid_horizon"
    assert invalid.forecast_csv == ""
    assert invalid.forecast_table.empty


def test_missing_months_require_an_explicit_choice() -> None:
    frame = _gap()
    before = frame.copy()
    rejected = build_forecast(frame, horizon=1, season_length=12, fill_missing=False)
    assert rejected.status == "error"
    assert rejected.error_code == "missing_periods"
    assert "not an observed sale" in (rejected.error_message or "")
    filled = _monthly(30)
    gap_row = pd.DataFrame({"order_date": [pd.Timestamp("2024-02-15")], "sales": [4.0]})
    gapped = pd.concat([filled.iloc[:1], filled.iloc[2:]], ignore_index=True)
    assert len(gapped) == 29
    filled_view = build_forecast(gapped, horizon=6, season_length=12, fill_missing=True)
    assert filled_view.status == "forecast"
    assert None in filled_view.history_sales
    assert any("unobserved" in warning for warning in filled_view.warnings)
    pd.testing.assert_frame_equal(frame, before)
    assert sales_overview(gapped).sales_total == pytest.approx(filled_view.historical_sales)


def test_short_negative_and_unusable_history() -> None:
    empty = pd.DataFrame({"order_date": pd.to_datetime([]), "sales": pd.Series(dtype=float)})
    assert build_forecast(empty).status == "insufficient_history"
    assert build_forecast(_monthly(1)).status == "insufficient_history"
    assert build_forecast(_monthly(4)).selection_reason
    assert "No model was selected" in (build_forecast(_monthly(4)).selection_reason or "")
    negative = _monthly(30, 4.0)
    negative.loc[0, "sales"] = -5.0
    view = build_forecast(negative)
    assert view.status == "forecast"
    assert view.historical_sales == pytest.approx(sales_overview(negative).sales_total)
    missing = pd.DataFrame({"order_date": pd.to_datetime(["2026-01-01"])})
    unavailable = build_forecast(missing)
    assert unavailable.status == "error"
    assert unavailable.error_code == "missing_field"
    assert unavailable.historical_sales is None


def test_cache_follows_dataset_and_configuration() -> None:
    frame = _monthly(30, 4.0)
    other = _monthly(30, 9.0)
    cache: dict[str, object] = {}
    first = load_forecast(cache, "dataset-a", frame, 6, 12, False)
    assert load_forecast(cache, "dataset-a", frame, 6, 12, False) is first
    assert load_forecast(cache, "dataset-b", other, 6, 12, False) is not first
    assert load_forecast(cache, "dataset-a", frame, 3, 12, False) is not first
    assert load_forecast(cache, "dataset-a", frame, 6, 6, False) is not first
    assert load_forecast(cache, "dataset-a", frame, 6, 12, True) is not first
    assert len(cache) == 5
    second = load_forecast(cache, "dataset-b", other, 6, 12, False)
    assert first.future_sales[0] != pytest.approx(second.future_sales[0])
    assert forecast_cache_key("dataset-a", 6, 12, False) in cache
    assert str(first.future_sales[0]) not in second.forecast_csv


def test_page_without_a_dataset_and_with_unusable_columns() -> None:
    app = AppTest.from_file(str(APP), default_timeout=60)
    app.run()
    assert not app.exception
    assert _visible(app, "No active dataset")
    assert _visible(app, "Monthly sales forecasting uses that canonical table")

    _publish(app, pd.DataFrame({"order_date": pd.to_datetime(["2026-01-01"])}), "missing-sales")
    assert not app.exception
    assert _visible(app, "sales is not in the table")

    _publish(
        app,
        pd.DataFrame({"order_date": pd.to_datetime(["2026-01-01"]), "sales": ["abc"]}),
        "text-sales",
    )
    assert not app.exception
    assert _visible(app, "not a numeric measure")


def test_page_shows_engine_results_and_reuses_the_cache() -> None:
    frame = _monthly(30, 4.0)
    payload = "Order Date,Sales\n" + "\n".join(
        f"{stamp:%Y-%m-%d},4" for stamp in frame["order_date"]
    )
    app = AppTest.from_file(str(APP), default_timeout=90)
    app.run()
    _upload(app, payload.encode())
    assert not app.exception
    active = app.session_state["active_dataset"]
    before = active.frame.copy()
    view = build_forecast(active.frame, horizon=6, season_length=12)
    assert _metric(app, "Total historical sales") == format_amount(view.historical_sales)
    assert _metric(app, "Historical months") == "30"
    assert _metric(app, "Forecast horizon") == "6"
    assert _metric(app, "Selected forecasting model") == view.selected_label
    assert _metric(app, "Forecasted total sales") == format_amount(view.forecast_total)
    assert view.holdout is not None
    assert _metric(app, "Holdout WAPE") == format_metric(view.holdout.wape, "rate")
    assert _visible(app, "was not used to select the model")
    assert any("Naive" in table.value.to_string() for table in app.dataframe)
    button = next(item for item in app.download_button if item.label == "Download monthly forecast")
    assert button.proto.url
    pd.testing.assert_frame_equal(active.frame, before)
    key = forecast_cache_key(active.dataset_id, 6, 12, False)
    cached = app.session_state["analytics_cache"][key]
    assert format_amount(float(active.frame["sales"].sum())) == format_amount(view.historical_sales)
    app.run()
    assert app.session_state["analytics_cache"][key] is cached
    assert not app.exception

    next(box for box in app.number_input if box.label == "Forecast horizon (months)").set_value(3).run()
    assert _metric(app, "Forecast horizon") == "3"
    horizon_key = forecast_cache_key(active.dataset_id, 3, 12, False)
    assert horizon_key in app.session_state["analytics_cache"]
    assert app.session_state["analytics_cache"][horizon_key] is not cached

    next(box for box in app.number_input if box.label == "Seasonal period (months)").set_value(6).run()
    season_key = forecast_cache_key(active.dataset_id, 3, 6, False)
    assert season_key in app.session_state["analytics_cache"]

    next(box for box in app.selectbox if box.label == "Missing months").set_value(
        "Fill missing months with zero"
    ).run()
    filled_key = forecast_cache_key(active.dataset_id, 3, 6, True)
    assert filled_key in app.session_state["analytics_cache"]
    assert not app.exception


def test_page_explains_a_short_history_and_a_missing_month() -> None:
    app = AppTest.from_file(str(APP), default_timeout=60)
    app.run()
    _upload(app, b"Order Date,Sales\n2026-01-05,10\n2026-02-05,30\n")
    assert not app.exception
    assert _visible(app, "No model was selected")
    assert _metric(app, "Selected forecasting model") == "Unavailable"
    assert _metric(app, "Forecasted total sales") == "Unavailable"
    assert not any(item.label == "Download monthly forecast" for item in app.download_button)

    _upload(app, b"Order Date,Sales\n2026-01-15,10\n2026-03-15,30\n")
    assert not app.exception
    assert _visible(app, "no transactions")
    assert _visible(app, "not an observed sale")
    sales = app.session_state["active_dataset"].frame.copy()
    next(box for box in app.selectbox if box.label == "Missing months").set_value(
        "Fill missing months with zero"
    ).run()
    assert not app.exception
    assert not _visible(app, "no transactions")
    pd.testing.assert_frame_equal(app.session_state["active_dataset"].frame, sales)


def test_existing_sales_output_is_unchanged_by_the_forecast_view() -> None:
    frame = _monthly(8, 5.0)
    dataset = ActiveDataset(
        dataset_id="sample",
        source_name="sample.csv",
        row_count=len(frame),
        column_count=2,
        columns=("order_date", "sales"),
        frame=frame,
        capabilities=detect_capabilities(frame),
    )
    before = dataset.frame.copy()
    overview = sales_overview(dataset.frame)
    build_forecast(dataset.frame, horizon=1, season_length=2)
    assert sales_overview(dataset.frame).sales_total == overview.sales_total
    pd.testing.assert_frame_equal(dataset.frame, before)


def _upload(app: AppTest, payload: bytes) -> None:
    raw = pd.read_csv(BytesIO(payload), dtype=str)
    suggestion = suggest_column_mapping(list(raw.columns))
    mapping = {item.source_column: item.canonical_field for item in suggestion.accepted}
    validation = validate_upload(raw, mapping)
    assert validation.ok and validation.canonical_frame is not None
    _publish(app, validation.canonical_frame, hashlib.sha256(payload).hexdigest())


def _publish(app: AppTest, frame: pd.DataFrame, digest: str) -> None:
    app.session_state["active_dataset"] = ActiveDataset(
        dataset_id=digest,
        source_name="sample.csv",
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
