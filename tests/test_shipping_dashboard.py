"""Shipping analytics page calculations and behavior."""

from __future__ import annotations

from tests.optional_sample import optional_cleaned_sample
from datetime import date
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

from dashboard.shipping_data import build_shipping, load_shipping
from dashboard.state import ActiveDataset
from src.analytics.capabilities import detect_capabilities

APP = Path(__file__).resolve().parents[1] / "dashboard" / "app.py"


def _shop() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "order_id": ["O1", "O1", "O2", "O3", "O4", "O5", "O6", "O6", "O7", "O7", None],
            "order_date": pd.to_datetime(
                [
                    "2026-01-01",
                    "2026-01-01",
                    "2026-01-01",
                    "2026-01-10",
                    "2026-01-05",
                    None,
                    "2026-01-02",
                    "2026-01-02",
                    "2026-01-03",
                    "2026-01-03",
                    "2026-01-01",
                ]
            ),
            "ship_date": pd.to_datetime(
                [
                    "2026-01-01",
                    "2026-01-01",
                    "2026-01-04",
                    "2026-01-08",
                    None,
                    "2026-01-06",
                    "2026-01-03",
                    "2026-01-06",
                    "2026-01-03",
                    "2026-01-03",
                    "2026-01-02",
                ]
            ),
            "ship_mode": [
                "Standard",
                "Standard",
                "Second",
                "Standard",
                "Standard",
                "Second",
                "Standard",
                "Standard",
                "Standard",
                "Second",
                "Standard",
            ],
            "sales": [50.0, 10.0, 30.0, 20.0, 8.0, 4.0, 6.0, 7.0, 9.0, 11.0, 5.0],
            "profit": [10.0, -2.0, 5.0, -15.0, 2.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            "region": ["West", "West", "East", "West", "East", "West", "East", "East", "West", "West", None],
            "segment": [
                "Consumer",
                "Consumer",
                "Corporate",
                "Consumer",
                "Home",
                "Consumer",
                "Corporate",
                "Corporate",
                "Consumer",
                "Consumer",
                None,
            ],
        }
    )


def _kpi(model, label: str):
    return next(item for item in model.kpis if item.label == label)


def test_order_and_line_metrics_duration_and_modes() -> None:
    frame = _shop()
    before = frame.copy()
    model = build_shipping(frame, None, None, threshold_days=2)
    assert _kpi(model, "Total Order Lines").value == "11"
    assert _kpi(model, "Unique Orders").value == "7"
    assert _kpi(model, "Orders with Valid Order-to-Shipment Duration").value == "3"
    assert _kpi(model, "Average Order-to-Shipment Duration").value == "1"
    assert _kpi(model, "Median Order-to-Shipment Duration").value == "0"
    assert _kpi(model, "Same-Day Shipment Percentage").value == "66.7%"
    assert _kpi(model, "Orders Missing Shipping Dates").value == "1"
    assert _kpi(model, "Orders with Invalid Shipping Durations").value == "1"
    assert any("not a delivery time" in note for note in model.notes)
    assert any("caused" in note for note in model.notes)
    assert any("not a carrier commitment" in note for note in model.notes)
    assert list(model.duration_table["duration_days"]) == [0, 3]
    assert int(model.duration_table.set_index("duration_days").loc[0, "order_count"]) == 2
    assert int(model.duration_table.set_index("duration_days").loc[0, "line_count"]) == 4
    assert model.duration_table.set_index("duration_days").loc[0, "sales"] == 80
    assert model.duration_table.set_index("duration_days").loc[3, "profit"] == 5
    assert model.mode_table.set_index("ship_mode").loc["Standard", "order_count"] == 4
    assert model.mode_table.set_index("ship_mode").loc["Standard", "profit"] == -1
    assert model.split_mode_count == 1
    groups = model.threshold_table.set_index("group")
    assert list(groups.index) == ["Within threshold", "Above threshold"]
    assert "late" not in " ".join(groups.index)
    assert groups.loc["Within threshold", "order_count"] == 2
    assert groups.loc["Above threshold", "sales"] == 30
    assert model.above_share == 1 / 3
    assert model.region_table.set_index("region").loc["West", "sales"] == 104
    assert model.segment_table.set_index("segment").loc["Consumer", "sales"] == 104
    assert model.inconsistent_table.loc[0, "order_id"] == "O6"
    assert "O6" in model.inconsistent_csv
    assert "0" in model.duration_csv
    assert model.unidentified_line_count == 1
    assert model.missing_order_date_orders == 1
    pd.testing.assert_frame_equal(frame, before)


def test_filters_thresholds_conflicts_and_edge_cases() -> None:
    frame = _shop()
    before = frame.copy()
    standard = build_shipping(frame, None, None, ship_mode="Standard")
    assert _kpi(standard, "Unique Orders").value == "4"
    assert standard.mode_table.set_index("ship_mode").index.tolist() == ["Standard"]
    assert any("conflicting ship_mode" in note for note in standard.notes)
    assert standard.split_mode_count == 0
    west = build_shipping(frame, None, None, region="West")
    assert _kpi(west, "Total Order Lines").value == "6"
    assert "East" not in set(west.region_table["region"])
    day = build_shipping(frame, date(2026, 1, 1), date(2026, 1, 1))
    assert _kpi(day, "Unique Orders").value == "2"
    assert _kpi(day, "Total Order Lines").value == "4"

    partial = pd.DataFrame(
        {
            "order_id": ["O1", "O1"],
            "order_date": pd.to_datetime(["2026-01-01", "2026-01-05"]),
            "ship_date": pd.to_datetime(["2026-01-02", "2026-01-06"]),
            "ship_mode": ["Ground", "Ground"],
            "sales": [10.0, 10.0],
        }
    )
    held = build_shipping(partial, date(2026, 1, 1), date(2026, 1, 1))
    assert held.duration_table.empty
    assert any("partial order" in note for note in held.notes)

    duplicate = pd.DataFrame(
        {
            "order_id": ["O1", "O1"],
            "order_date": pd.to_datetime(["2026-01-01", "2026-01-01"]),
            "ship_date": pd.to_datetime(["2026-01-03", "2026-01-03"]),
            "ship_mode": ["Ground", "Ground"],
            "sales": [10.0, 10.0],
            "profit": [2.0, 2.0],
        }
    )
    repeated = build_shipping(duplicate, None, None)
    assert _kpi(repeated, "Unique Orders").value == "1"
    assert _kpi(repeated, "Total Order Lines").value == "2"
    assert _kpi(repeated, "Average Order-to-Shipment Duration").value == "2"
    assert int(repeated.duration_table.loc[0, "line_count"]) == 2

    wider = build_shipping(duplicate, None, None, threshold_days=1)
    assert wider.threshold_table.set_index("group").loc["Above threshold", "order_count"] == 1
    exact = build_shipping(duplicate, None, None, threshold_days=2)
    assert exact.threshold_table.set_index("group").loc["Within threshold", "order_count"] == 1

    zeros = build_shipping(
        pd.DataFrame(
            {
                "order_id": ["A"],
                "order_date": pd.to_datetime(["2026-01-01"]),
                "ship_date": pd.to_datetime(["2026-01-01"]),
                "ship_mode": ["Ground"],
                "sales": [0.0],
                "profit": [-1.0],
            }
        ),
        None,
        None,
    )
    assert zeros.margin_by_mode is None
    assert zeros.mode_table.loc[0, "profit"] == -1

    modes_only = build_shipping(
        pd.DataFrame(
            {
                "order_id": ["A"],
                "order_date": pd.to_datetime(["2026-01-01"]),
                "ship_mode": ["Ground"],
                "sales": [5.0],
            }
        ),
        None,
        None,
    )
    assert _kpi(modes_only, "Average Order-to-Shipment Duration").value == "Unavailable"
    assert modes_only.duration_table.empty

    cache: dict[str, object] = {"discounts|other": "kept"}
    first = load_shipping(cache, "one", frame, None, None, None, None, 2)
    second = load_shipping(cache, "one", frame, None, None, None, None, 2)
    assert first is second
    assert cache["discounts|other"] == "kept"
    pd.testing.assert_frame_equal(frame, before)


@optional_cleaned_sample
def test_shipping_page_empty_state_filters_threshold_and_exports() -> None:
    app = AppTest.from_file(str(APP), default_timeout=60)
    app.run()
    _section(app).set_value("Shipping").run()
    assert not app.exception
    assert app.session_state["active_dataset"].row_count == 9994
    assert not any(button.label == "Open Data Upload" for button in app.button)

    _install(app, pd.DataFrame({"order_date": pd.to_datetime(["2026-01-01"]), "sales": [8.0]}))
    _section(app).set_value("Shipping").run()
    assert not app.exception
    assert _visible(app, "ship_date or ship_mode")
    assert "Total Order Lines" not in {metric.label for metric in app.metric}

    frame = _shop()
    stored = frame.copy()
    _install(app, frame)
    _section(app).set_value("Shipping").run()
    assert not app.exception
    metrics = {metric.label: str(metric.value) for metric in app.metric}
    assert metrics["Total Order Lines"] == "10"
    assert metrics["Unique Orders"] == "6"
    assert metrics["Same-Day Shipment Percentage"] == "66.7%"
    assert _visible(app, "not a delivery time")
    assert _visible(app, "O6")
    assert _visible(app, "no order date")
    next(box for box in app.selectbox if box.label == "Ship mode").set_value("Second").run()
    assert not app.exception
    metrics = {metric.label: str(metric.value) for metric in app.metric}
    assert metrics["Unique Orders"] == "1"
    next(box for box in app.selectbox if box.label == "Ship mode").set_value("All ship modes").run()
    next(box for box in app.selectbox if box.label == "Region").set_value("West").run()
    assert not app.exception
    metrics = {metric.label: str(metric.value) for metric in app.metric}
    assert metrics["Total Order Lines"] == "5"
    next(box for box in app.selectbox if box.label == "Region").set_value("All regions").run()
    app.number_input[0].set_value(0).run()
    assert not app.exception
    assert _visible(app, "Above threshold")
    labels = [button.label for button in app.download_button]
    assert "Download shipping overview" in labels
    assert "Download shipping duration distribution" in labels
    assert "Download shipping mode performance" in labels
    assert "Download threshold analysis" in labels
    assert "Download regional shipping performance" in labels
    assert "Download customer-segment shipping performance" in labels
    assert "Download inconsistent orders" in labels
    pd.testing.assert_frame_equal(app.session_state["active_dataset"].frame, stored)


def _install(app: AppTest, frame: pd.DataFrame) -> None:
    app.session_state["active_dataset"] = ActiveDataset(
        dataset_id="sample",
        source_name="sample.csv",
        row_count=len(frame),
        column_count=len(frame.columns),
        columns=tuple(frame.columns),
        frame=frame,
        capabilities=detect_capabilities(frame),
    )
    app.session_state["validation_report"] = _Ready(frame)
    app.session_state["assignments"] = ()
    app.session_state["file_token"] = "sample"
    app.session_state["file_name"] = "sample.csv"
    app.session_state["date_format_choice"] = "Automatic (unambiguous dates only)"


def _section(app: AppTest):
    return next(item for item in app.radio if list(item.options)[:2] == ["Overview", "Sales"])


def _visible(app: AppTest, text: str) -> bool:
    chunks = [str(item.value) for item in list(app.markdown) + list(app.info) + list(app.caption) + list(app.warning)]
    chunks.extend(element.value.to_string() for element in app.dataframe if hasattr(element.value, "to_string"))
    return any(text in chunk for chunk in chunks)


class _Ready:
    def __init__(self, frame: pd.DataFrame) -> None:
        self.ready = True
        self.canonical_frame = frame
        self.valid_count = len(frame)
