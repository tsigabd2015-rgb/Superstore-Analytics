"""Customer analytics page calculations and behavior."""

from __future__ import annotations

from tests.optional_sample import optional_cleaned_sample
from datetime import date
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

from dashboard.customer_data import build_customers, load_customers, orders_for_customer
from dashboard.state import ActiveDataset
from src.analytics.capabilities import detect_capabilities

APP = Path(__file__).resolve().parents[1] / "dashboard" / "app.py"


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
        }
    )


def _kpi(model, label: str):
    return next(item for item in model.kpis if item.label == label)


def test_identified_customers_repeat_orders_and_ambiguous_lines() -> None:
    frame = _shop()
    before = frame.copy()
    model = build_customers(frame, None, None)
    assert _kpi(model, "Total Identified Customers").value == "2"
    assert _kpi(model, "Total Sales Attributed to Identified Customers").value == "$135.00"
    assert _kpi(model, "Average Customer Sales").value == "$67.50"
    assert _kpi(model, "Average Orders per Customer").value == "1.50"
    assert _kpi(model, "Repeat Customer Count").value == "1"
    assert _kpi(model, "Repeat Customer Percentage").value == "50.0%"
    assert _kpi(model, "Average Customer Order Value").value == "$45.00"
    assert model.one_time_count == 1
    assert model.repeat_count == 1
    assert model.frequency is not None and model.frequency.x == ("1", "2")
    assert "not order lines" in (model.frequency.note or "")
    assert any("no customer_id" in note for note in model.notes)
    assert any("not assigned" in note for note in model.notes)
    assert model.ambiguous_csv is not None and "O5" in model.ambiguous_csv
    history = orders_for_customer(model.orders_table, "C1")
    assert list(history["order_id"]) == ["O1", "O2"]
    assert float(history.loc[history["order_id"].eq("O1"), "sales"].iloc[0]) == 15
    assert "O5" not in set(history["order_id"])
    assert "C1" in model.performance_csv and "C2" in model.contribution_csv
    assert model.reference_label is not None and "02 Mar 2026" in model.reference_label
    assert model.rfm_note is not None and "were not assigned" in model.rfm_note
    pd.testing.assert_frame_equal(frame, before)


def test_duplicate_names_conflicts_and_negative_profit() -> None:
    frame = _shop()
    frame["customer_name"] = ["Ada", "Pat", "Ada", "Ada", None, "Ada", "Ada"]
    frame.loc[frame["order_id"].eq("O3"), "profit"] = -10
    model = build_customers(frame, None, None, limit=2)
    assert model.top_by_sales is not None
    assert "C1" in model.top_by_sales.x
    assert "C2 · Ada" in model.top_by_sales.x
    assert "Pat" not in "".join(model.top_by_sales.x)
    assert model.top_by_sales.note is not None and "not combined" in model.top_by_sales.note
    assert model.top_by_profit is not None
    assert (model.performance_table["profit"] < 0).any()
    assert "were not merged" not in (model.notes or [""])[0]


def test_missing_order_ids_do_not_count_lines_as_orders() -> None:
    frame = pd.DataFrame(
        {
            "customer_id": ["C1", "C1", None],
            "order_date": pd.to_datetime(["2026-01-01", "2026-01-02", "2026-01-03"]),
            "sales": [10.0, 5.0, 7.0],
        }
    )
    model = build_customers(frame, None, None)
    assert _kpi(model, "Total Identified Customers").value == "1"
    assert _kpi(model, "Total Sales Attributed to Identified Customers").value == "$15.00"
    assert _kpi(model, "Repeat Customer Count").value == "Unavailable"
    assert "not counted as orders" in (_kpi(model, "Repeat Customer Count").note or "")
    assert model.frequency is None
    assert model.rfm_csv is None
    assert model.top_by_orders is None
    assert any("no customer_id" in note for note in model.notes)


def test_date_filter_segment_filter_and_scored_rfm() -> None:
    frame = _shop()
    before = frame.copy()
    january = build_customers(frame, date(2026, 1, 1), date(2026, 1, 31))
    assert _kpi(january, "Total Sales Attributed to Identified Customers").value == "$15.00"
    assert _kpi(january, "Total Identified Customers").value == "1"
    assert _kpi(january, "Repeat Customer Count").value == "0"
    assert january.reference_label is not None and "02 Jan 2026" in january.reference_label

    population = _varied_customers()
    full = build_customers(population, None, None)
    assert full.rfm_table["recency_score"].notna().all()
    assert "were not assigned" not in (full.rfm_note or "")
    counts = full.rfm_table["segment"].value_counts()
    name = str(counts.index[0])
    narrowed = build_customers(population, None, None, segment=name)
    assert _kpi(narrowed, "Total Identified Customers").value == f"{int(counts.loc[name]):,}"
    assert any("were not recalculated" in note for note in narrowed.notes)
    assert narrowed.reference_label == full.reference_label
    pd.testing.assert_frame_equal(frame, before)


def test_cache_keeps_period_and_segment_apart() -> None:
    frame = _shop()
    cache: dict[str, object] = {"products|other": "kept"}
    first = load_customers(cache, "one", frame, None, None, None, 10)
    second = load_customers(cache, "one", frame, None, None, None, 10)
    january = load_customers(cache, "one", frame, date(2026, 1, 1), date(2026, 1, 31), None, 10)
    assert first is second
    assert _kpi(january, "Total Sales Attributed to Identified Customers").value == "$15.00"
    assert cache["products|other"] == "kept"


@optional_cleaned_sample
def test_customer_page_empty_state_history_and_exports() -> None:
    app = AppTest.from_file(str(APP), default_timeout=180)
    app.run()
    _section(app).set_value("Customers").run()
    assert not app.exception
    assert app.session_state["active_dataset"].row_count == 9994
    assert not any(button.label == "Open Data Upload" for button in app.button)

    _install(app, pd.DataFrame({"order_date": pd.to_datetime(["2026-01-01"]), "sales": [8.0]}))
    _section(app).set_value("Customers").run()
    assert not app.exception
    assert _visible(app, "customer_id, order_date, and sales")
    assert "Total Identified Customers" not in {metric.label for metric in app.metric}

    frame = _shop()
    stored = frame.copy()
    _install(app, frame)
    _section(app).set_value("Customers").run()
    assert not app.exception
    metrics = {metric.label: str(metric.value) for metric in app.metric}
    assert metrics["Total Sales Attributed to Identified Customers"] == "$135.00"
    assert metrics["Repeat Customer Percentage"] == "50.0%"
    assert _visible(app, "02 Mar 2026")
    assert _visible(app, "were not assigned")
    next(box for box in app.selectbox if box.label == "Customer").set_value("C1").run()
    assert not app.exception
    assert _visible(app, "O1") or any("O1" in str(item.value) for item in app.dataframe)
    labels = [button.label for button in app.download_button]
    assert "Download customer performance" in labels
    assert "Download customer contribution" in labels
    assert "Download RFM segmentation" in labels
    assert "Download customer order history" in labels
    assert "Download ambiguous orders" in labels
    app.date_input[0].set_value((date(2026, 1, 1), date(2026, 1, 31))).run()
    assert not app.exception
    metrics = {metric.label: str(metric.value) for metric in app.metric}
    assert metrics["Total Sales Attributed to Identified Customers"] == "$15.00"
    pd.testing.assert_frame_equal(app.session_state["active_dataset"].frame, stored)


def _varied_customers() -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    specs = (
        ("C1", 1, 10.0, "2026-01-01"),
        ("C2", 2, 20.0, "2026-02-01"),
        ("C3", 3, 30.0, "2026-03-01"),
        ("C4", 4, 40.0, "2026-04-01"),
        ("C5", 5, 80.0, "2026-05-01"),
        ("C6", 1, 5.0, "2026-01-15"),
    )
    for customer, orders, sales, latest in specs:
        for index in range(orders):
            rows.append(
                {
                    "order_id": f"{customer}-{index}",
                    "customer_id": customer,
                    "order_date": pd.Timestamp(latest) if index == 0 else pd.Timestamp("2026-01-01"),
                    "sales": sales if index == 0 else 1.0,
                }
            )
    return pd.DataFrame(rows)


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
