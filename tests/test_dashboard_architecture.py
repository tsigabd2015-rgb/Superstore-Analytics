"""Public dashboard navigation and in-session dataset handling."""

from __future__ import annotations

from tests.optional_sample import optional_cleaned_sample
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

from dashboard.components.sidebar import PUBLIC_NAVIGATION
from dashboard.pages import PUBLIC_PAGES
from dashboard.state import ActiveDataset, dataset_id
from src.analytics.capabilities import detect_capabilities

APP = Path(__file__).resolve().parents[1] / "dashboard" / "app.py"


def test_navigation_lists_the_seven_public_sections() -> None:
    assert tuple(PUBLIC_PAGES) == PUBLIC_NAVIGATION
    assert PUBLIC_NAVIGATION == (
        "Overview",
        "Sales",
        "Products",
        "Customers",
        "Regions",
        "Discounts",
        "Shipping",
    )


def test_dataset_id_changes_when_the_mapping_or_file_bytes_change() -> None:
    original = dataset_id("hash-a", None, "Automatic", (("Sales", "sales"),), 1)
    changed = dataset_id("hash-a", None, "Automatic", (("Sales", None),), 1)
    assert original != changed
    assert dataset_id("hash-a", None, "Automatic", (("Sales", "sales"),), 1) == original
    assert dataset_id("hash-b", None, "Automatic", (("Sales", "sales"),), 1) != original
    assert dataset_id("hash-a", None, "MM/DD/YYYY", (("Sales", "sales"),), 1) != original
    assert dataset_id("hash-a", "Returns", "Automatic", (("Sales", "sales"),), 1) != original


@optional_cleaned_sample
def test_sidebar_renders_each_public_section() -> None:
    app = AppTest.from_file(str(APP), default_timeout=120)
    app.run()
    assert not app.exception
    navigation = _navigation(app)
    assert tuple(navigation.options) == PUBLIC_NAVIGATION
    assert app.session_state["active_dataset"].row_count == 9994
    expected = {
        "Overview": "Executive Overview",
        "Sales": "Order dates, sales, and how those sales differ by period, region, category, and customer segment.",
        "Products": "Category, product, and margin performance for the selected filters.",
        "Customers": "Identified customers, repeat purchasing, and RFM segments for the selected order dates.",
        "Regions": "Recorded country, region, state, and city performance for the selected filters.",
        "Discounts": "Recorded discounts, discount bands, customer segments, products, and observed profit for the selected filters.",
        "Shipping": "Order-to-shipment duration and ship-mode performance for the selected filters.",
    }
    for section, text in expected.items():
        _navigation(app).set_value(section).run()
        assert not app.exception
        assert _visible(app, text)
    assert not app.get("file_uploader")
    assert not any(button.label == "Open Data Upload" for button in app.button)


@optional_cleaned_sample
def test_canonical_dataset_persists_across_pages_and_a_session_frame_is_rendered() -> None:
    app = AppTest.from_file(str(APP), default_timeout=120)
    app.run()
    first_id = app.session_state["active_dataset"].dataset_id
    app.session_state["analytics_cache"] = {"sales": "stale"}
    for section in PUBLIC_NAVIGATION:
        _navigation(app).set_value(section).run()
        assert not app.exception, section
        assert app.session_state["active_dataset"].dataset_id == first_id
        assert app.session_state["analytics_cache"]["sales"] == "stale"
    frame = pd.DataFrame(
        {
            "order_date": pd.to_datetime(["2026-01-05"]),
            "sales": [10.0],
        }
    )
    app.session_state["active_dataset"] = ActiveDataset(
        dataset_id="sample",
        source_name="sample.csv",
        row_count=1,
        column_count=2,
        columns=("order_date", "sales"),
        frame=frame,
        capabilities=detect_capabilities(frame),
    )
    _navigation(app).set_value("Overview").run()
    assert not app.exception
    metrics = {metric.label: str(metric.value) for metric in app.metric}
    assert metrics["Total Sales"] == "$10.00"
    assert metrics["Total Order Lines"] == "1"
    assert app.session_state["active_dataset"].source_name == "sample.csv"


def _navigation(app: AppTest):
    return next(item for item in app.radio if list(item.options)[:2] == ["Overview", "Sales"])


def _visible(app: AppTest, text: str) -> bool:
    chunks = [str(item.value) for item in app.markdown]
    chunks.extend(str(item.value) for item in app.info)
    chunks.extend(str(item.value) for item in app.caption)
    return any(text in chunk for chunk in chunks)
