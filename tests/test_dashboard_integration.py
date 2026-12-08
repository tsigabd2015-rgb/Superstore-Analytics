"""Public dashboard checks, plus the retained upload page.

Upload behaviour is exercised on ``dashboard/legacy_pages/data_upload.py``. It is not
part of the public navigation.
"""

from __future__ import annotations

import hashlib
from datetime import date
from io import BytesIO
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

from dashboard.components.sidebar import PUBLIC_NAVIGATION
from dashboard.sales_data import build_sales
from dashboard.state import ActiveDataset, dataset_id
from src.analytics.capabilities import detect_capabilities
from src.analytics.sales import sales_overview

APP = Path(__file__).resolve().parents[1] / "dashboard" / "app.py"
UPLOAD = Path(__file__).resolve().parents[1] / "dashboard" / "legacy_pages" / "data_upload.py"

RETAILER_A = (
    "Invoice Number,Transaction Date,Revenue,Client Code,Product Group\n"
    "A1,2026-01-15,40,C1,Furniture\n"
    "A1,2026-02-15,10,C1,Office\n"
).encode()
RETAILER_B = (
    "Order Ref,Purchase Date,Net Sales,Buyer ID,Department,Territory\n"
    "B1,2026-03-01,25,U1,Tools,North\n"
    "B2,2026-03-02,5,U2,Tools,South\n"
).encode()
RANGE = (
    "Order Date,Sales,Category,Profit\n"
    "2026-01-05,10,Furniture,2\n"
    "2026-02-05,30,Office,-4\n"
).encode()


def test_same_bytes_keep_one_identity_and_other_changes_do_not() -> None:
    mapping = (("Order Date", "order_date"), ("Sales", "sales"))
    original = dataset_id("abc", None, "Automatic (unambiguous dates only)", mapping, 2)
    assert dataset_id("abc", None, "Automatic (unambiguous dates only)", mapping, 2) == original
    assert dataset_id("def", None, "Automatic (unambiguous dates only)", mapping, 2) != original
    assert dataset_id("abc", None, "MM/DD/YYYY", mapping, 2) != original
    assert dataset_id("abc", "Returns", "Automatic (unambiguous dates only)", mapping, 2) != original
    assert dataset_id("abc", None, "Automatic (unambiguous dates only)", (("Order Date", None), ("Sales", "sales")), 2) != original


def test_filtered_sales_export_omits_rows_outside_the_range() -> None:
    frame = pd.DataFrame(
        {
            "order_date": pd.to_datetime(["2026-01-05", "2026-02-05"]),
            "sales": [10.0, 30.0],
        }
    )
    january = build_sales(frame, date(2026, 1, 1), date(2026, 1, 31), "month", "month")
    assert "10.00" in january.summary_csv
    assert "30.00" not in january.summary_csv
    assert "2026-02" not in january.period_csv
    full = build_sales(frame, date(2026, 1, 1), date(2026, 2, 28), "month", "month")
    assert "30.00" in full.summary_csv or "40.00" in full.summary_csv


def test_every_public_section_opens_and_missing_fields_stay_explicit() -> None:
    app = AppTest.from_file(str(APP), default_timeout=120)
    app.run()
    first_id = app.session_state["active_dataset"].dataset_id
    for section in PUBLIC_NAVIGATION:
        _navigation(app).set_value(section).run()
        assert not app.exception, section
        assert app.session_state["active_dataset"].dataset_id == first_id
        assert app.session_state["active_dataset"].row_count == 9994
    frame = pd.DataFrame(
        {
            "order_date": pd.to_datetime(["2026-01-05", "2026-02-05"]),
            "sales": [10.0, 30.0],
            "category": ["Furniture", "Office"],
            "profit": [2.0, -4.0],
        }
    )
    _install(app, frame)
    _navigation(app).set_value("Overview").run()
    assert _metric(app, "Total Sales") == "$40.00"
    app.date_input[0].set_value((date(2026, 1, 5), date(2026, 1, 5))).run()
    assert _metric(app, "Total Sales") == "$10.00"
    _navigation(app).set_value("Sales").run()
    assert _metric(app, "Total Sales") == "$10.00"
    assert any(button.label == "Reset to full date range" for button in app.button)
    _navigation(app).set_value("Products").run()
    assert _metric(app, "Total Sales") == "$10.00"
    _navigation(app).set_value("Customers").run()
    assert _visible(app, "customer_id")
    _navigation(app).set_value("Regions").run()
    assert _visible(app, "country, region, state, or city")
    _navigation(app).set_value("Discounts").run()
    assert _visible(app, "discount and sales")
    _navigation(app).set_value("Shipping").run()
    assert _visible(app, "ship_date or ship_mode")
    options = list(_navigation(app).options)
    for retired in ("Data Upload", "Data Management", "Predictive Analytics", "Settings"):
        assert retired not in options


def test_replacing_upload_bytes_changes_the_validated_table() -> None:
    app = AppTest.from_file(str(UPLOAD), default_timeout=60)
    app.run()
    _load(app, "orders.csv", RANGE)
    _click(app, "Validate dataset")
    first = _report(app)
    assert first.ready
    assert float(first.canonical_frame["sales"].sum()) == 40.0
    assert app.session_state["file_hash"] == hashlib.sha256(RANGE).hexdigest()
    replacement = (
        b"Order Date,Sales,Category,Profit\n"
        b"2026-01-05,99,Furniture,1\n"
        b"2026-02-05,1,Office,1\n"
    )
    app.get("file_uploader")[0].upload("orders.csv", replacement).run()
    _click(app, "Continue")
    _click(app, "Continue")
    _click(app, "Continue")
    _click(app, "Validate dataset")
    assert not app.exception
    second = _report(app)
    assert second.ready
    assert float(second.canonical_frame["sales"].sum()) == 100.0
    assert app.session_state["file_hash"] == hashlib.sha256(replacement).hexdigest()
    assert float(first.canonical_frame["sales"].sum()) == 40.0


def test_same_upload_bytes_keep_the_hash_and_removal_clears_it() -> None:
    payload = b"Order Date,Sales\n2026-03-01,7\n"
    app = AppTest.from_file(str(UPLOAD), default_timeout=60)
    app.run()
    _load(app, "orders.csv", payload)
    _click(app, "Validate dataset")
    first_hash = app.session_state["file_hash"]
    assert _report(app).ready
    assert float(_report(app).canonical_frame["sales"].sum()) == 7.0
    app.get("file_uploader")[0].upload("orders.csv", payload).run()
    _click(app, "Continue")
    _click(app, "Continue")
    _click(app, "Continue")
    _click(app, "Validate dataset")
    assert app.session_state["file_hash"] == first_hash
    assert _report(app).ready
    app.get("file_uploader")[0].clear().run()
    assert app.session_state["file_bytes"] is None
    assert app.session_state["validation_report"] is None


def test_worksheet_change_uses_the_selected_sheet() -> None:
    buffer = BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        pd.DataFrame({"Order Date": ["2026-01-05"], "Sales": [10]}).to_excel(writer, sheet_name="First", index=False)
        pd.DataFrame({"Order Date": ["2026-01-05"], "Sales": [25]}).to_excel(writer, sheet_name="Second", index=False)
    app = AppTest.from_file(str(UPLOAD), default_timeout=60)
    app.run()
    _load(app, "orders.xlsx", buffer.getvalue())
    _click(app, "Validate dataset")
    assert float(_report(app).canonical_frame["sales"].sum()) == 10.0
    next(box for box in app.selectbox if box.label == "Worksheet").set_value("Second").run()
    _click(app, "Continue")
    _click(app, "Continue")
    _click(app, "Continue")
    _click(app, "Validate dataset")
    assert not app.exception
    assert float(_report(app).canonical_frame["sales"].sum()) == 25.0


def test_two_retailer_shapes_use_the_canonical_mapping() -> None:
    app = AppTest.from_file(str(UPLOAD), default_timeout=60)
    app.run()
    _load(app, "retailer-a.csv", RETAILER_A)
    _click(app, "Validate dataset")
    assert not app.exception
    first = _report(app)
    assert first.ready
    assert {"order_id", "order_date", "sales", "customer_id", "category"} <= set(first.canonical_frame.columns)
    assert float(first.canonical_frame["sales"].sum()) == 50.0
    assert first.canonical_frame["customer_id"].nunique() == 1

    app.get("file_uploader")[0].upload("retailer-b.csv", RETAILER_B).run()
    _click(app, "Continue")
    _click(app, "Continue")
    _map(app, "Order Ref", "order_id")
    _map(app, "Net Sales", "sales")
    _map(app, "Territory", "region")
    _click(app, "Continue")
    _click(app, "Validate dataset")
    assert not app.exception
    second = _report(app)
    assert second.ready
    assert {"order_id", "order_date", "sales", "customer_id", "category", "region"} <= set(second.canonical_frame.columns)
    assert float(second.canonical_frame["sales"].sum()) == 30.0


def test_edge_cases_show_messages_instead_of_exceptions() -> None:
    app = AppTest.from_file(str(UPLOAD), default_timeout=60)
    app.run()
    app.get("file_uploader")[0].upload("empty.csv", b"\n").run()
    assert not app.exception
    assert _visible(app, "empty")
    app.get("file_uploader")[0].upload("dupes.csv", b"Sales,Sales\n1,2\n").run()
    assert not app.exception
    assert _visible(app, "duplicate column")
    _load(app, "dates.csv", b"Order Date,Sales\n13/01/2026,8\n")
    _click(app, "Validate dataset")
    assert not app.exception
    assert _report(app).ready
    assert float(_report(app).canonical_frame["sales"].sum()) == 8.0
    next(box for box in app.selectbox if box.label == "Date format").set_value("MM/DD/YYYY").run()
    assert not app.exception
    assert _report(app).ready is False
    assert _visible(app, "date")
    next(box for box in app.selectbox if box.label == "Date format").set_value("DD/MM/YYYY").run()
    _click(app, "Validate dataset")
    assert _report(app).ready
    assert float(_report(app).canonical_frame["sales"].sum()) == 8.0
    app.get("file_uploader")[0].upload("one-day.csv", b"Order Date,Sales,Profit\n2026-04-01,0,-3\n").run()
    _click(app, "Continue")
    _click(app, "Continue")
    _click(app, "Continue")
    next(box for box in app.selectbox if box.label == "Date format").set_value(
        "Automatic (unambiguous dates only)"
    ).run()
    _click(app, "Validate dataset")
    assert not app.exception
    assert _report(app).ready
    assert float(_report(app).canonical_frame["sales"].sum()) == 0.0
    assert float(_report(app).canonical_frame["profit"].sum()) == -3.0
    app.get("file_uploader")[0].upload("bad-number.csv", b"Order Date,Sales\n2026-01-01,abc\n").run()
    _click(app, "Continue")
    _click(app, "Continue")
    _click(app, "Continue")
    _click(app, "Validate dataset")
    assert not app.exception
    assert _report(app).ready is False
    app.get("file_uploader")[0].upload("no-sales.csv", b"Order Date\n2026-01-01\n").run()
    _click(app, "Continue")
    _click(app, "Continue")
    _click(app, "Continue")
    _click(app, "Validate dataset")
    assert not app.exception
    assert _report(app).ready is False


def test_public_pages_agree_on_superstore_totals() -> None:
    app = AppTest.from_file(str(APP), default_timeout=180)
    app.run()
    assert not app.exception
    frame = app.session_state["active_dataset"].frame
    engine = sales_overview(frame)
    _navigation(app).set_value("Overview").run()
    assert _metric(app, "Total Sales") == "$2,297,200.86"
    assert _metric(app, "Total Profit") == "$286,397.02"
    _navigation(app).set_value("Sales").run()
    assert _metric(app, "Total Sales") == "$2,297,200.86"
    assert _metric(app, "Total Order Lines") == "9,994"
    assert _metric(app, "Unique Orders") == "5,009"
    _navigation(app).set_value("Products").run()
    assert _metric(app, "Total Sales") == "$2,297,200.86"
    assert _metric(app, "Total Profit") == "$286,397.02"
    assert _metric(app, "Distinct Products") == "1,862"
    _navigation(app).set_value("Regions").run()
    assert _metric(app, "Total Geographic Sales") == "$2,297,200.86"
    assert _metric(app, "Sales with Missing Geographic Information") == "$0.00"
    _navigation(app).set_value("Discounts").run()
    assert _metric(app, "Total Sales") == "$2,297,200.86"
    assert _metric(app, "Missing Discounts") == "0"
    assert _metric(app, "Invalid Discounts") == "0"
    _navigation(app).set_value("Shipping").run()
    assert _metric(app, "Total Order Lines") == f"{engine.line_count:,}"
    assert _metric(app, "Orders with Valid Order-to-Shipment Duration") == "5,009"
    _navigation(app).set_value("Customers").run()
    assert _metric(app, "Total Sales Attributed to Identified Customers") == "$2,297,200.86"
    _navigation(app).set_value("Sales").run()
    button = next(item for item in app.download_button if item.label == "Download sales summary")
    assert button.proto.url
    assert not app.exception


def _install(app: AppTest, frame: pd.DataFrame) -> None:
    app.session_state["active_dataset"] = ActiveDataset(
        dataset_id="sample",
        source_name="sample.csv",
        row_count=len(frame),
        column_count=len(frame.columns),
        columns=tuple(str(name) for name in frame.columns),
        frame=frame,
        capabilities=detect_capabilities(frame),
    )


def _load(app: AppTest, name: str, payload: bytes) -> None:
    app.get("file_uploader")[0].upload(name, payload).run()
    _click(app, "Continue")
    _click(app, "Continue")
    _click(app, "Continue")


def _click(app: AppTest, label: str) -> None:
    next(button for button in app.button if button.label == label).click().run()


def _map(app: AppTest, source: str, field: str) -> None:
    next(box for box in app.selectbox if box.label == f"Canonical field for {source}").set_value(field).run()


def _navigation(app: AppTest):
    return next(item for item in app.radio if list(item.options)[:2] == ["Overview", "Sales"])


def _report(app: AppTest):
    report = app.session_state["validation_report"]
    assert report is not None
    return report


def _metric(app: AppTest, label: str) -> str:
    found = {metric.label: str(metric.value) for metric in app.metric}
    assert label in found, found
    return found[label]


def _visible(app: AppTest, text: str) -> bool:
    chunks = [str(item.value) for item in list(app.markdown) + list(app.info) + list(app.caption) + list(app.warning) + list(app.error)]
    return any(text in chunk for chunk in chunks)
