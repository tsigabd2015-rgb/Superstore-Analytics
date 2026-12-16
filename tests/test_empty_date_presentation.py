"""Every public page uses the same notice when the selected dates have no lines."""

from __future__ import annotations

from tests.optional_sample import optional_cleaned_sample
from datetime import date
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

from dashboard.components.empty_selection import EMPTY_DATE_MESSAGE
from dashboard.customer_data import build_customers
from dashboard.discount_data import build_discounts
from dashboard.overview_data import build_overview
from dashboard.product_data import build_products
from dashboard.region_data import build_regions
from dashboard.sales_data import build_sales
from dashboard.shipping_data import build_shipping
from dashboard.state import ActiveDataset
from src.analytics.capabilities import detect_capabilities

APP = Path(__file__).resolve().parents[1] / "dashboard" / "app.py"
EMPTY = (date(2026, 2, 1), date(2026, 2, 28))
JANUARY = (date(2026, 1, 5), date(2026, 1, 5))
SECTIONS = ("Overview", "Sales", "Products", "Customers", "Regions", "Discounts", "Shipping")
HIDDEN = {
    "Overview": "No dated sales are available",
    "Sales": "Sales and profit over time",
    "Products": "Category performance",
    "Customers": "RFM segmentation",
    "Regions": "Profitability diagnostics",
    "Discounts": "Discount by product",
    "Shipping": "Shipping data quality",
}


def test_empty_dates_hide_analysis_on_every_builder() -> None:
    frame = _frame()
    overview = build_overview(frame, *EMPTY, "month")
    sales = build_sales(frame, *EMPTY, "month")
    products = build_products(frame, *EMPTY)
    customers = build_customers(frame, *EMPTY)
    regions = build_regions(frame, *EMPTY, level="region")
    discounts = build_discounts(frame, *EMPTY)
    shipping = build_shipping(frame, *EMPTY)
    for model in (overview, sales, products, customers, regions, discounts, shipping):
        assert any("No order lines fall in the selected dates." in note for note in model.notes)
        assert "01 Feb 2026" in " ".join(model.notes) or "Order dates 01 Feb 2026" in " ".join(model.notes)
        assert model.explanation.empty
    assert overview.trend is None
    assert overview.charts == ()
    assert _kpi(overview, "Total Sales").value == "Unavailable"
    assert _kpi(overview, "Profit Margin").value == "Unavailable"
    assert _kpi(sales, "Total Sales").value == "Unavailable"
    assert _kpi(sales, "Unique Orders").value == "Unavailable"
    assert sales.trend is None
    assert sales.growth is None
    assert all(item.sales_chart is None and item.share_chart is None for item in sales.comparisons)
    assert products.sales_by_category is None
    assert products.loss_chart is None
    assert products.pareto is None
    assert customers.top_by_sales is None
    assert customers.segment_sizes is None
    assert regions.top_by_sales is None
    assert regions.margin_chart is None
    assert discounts.sales_by_band is None
    assert discounts.product_chart is None
    assert shipping.orders_by_mode is None
    assert shipping.orders_by_duration is None


def test_recorded_january_keeps_the_existing_analysis() -> None:
    frame = _frame()
    sales = build_sales(frame, *JANUARY, "month")
    products = build_products(frame, *JANUARY)
    assert not any("No order lines fall in the selected dates." in note for note in sales.notes)
    assert _kpi(sales, "Total Sales").value == "$10.00"
    assert sales.trend is not None
    assert products.sales_by_category is not None
    assert _kpi(products, "Total Sales").value == "$10.00"


def test_category_filter_does_not_use_the_empty_date_note() -> None:
    products = build_products(_frame(), *JANUARY, category="Missing")
    assert any("No order lines match the selected filters." in note for note in products.notes)
    assert not any("No order lines fall in the selected dates." in note for note in products.notes)


@optional_cleaned_sample
def test_each_page_keeps_the_empty_date_filter_and_hides_charts() -> None:
    app = AppTest.from_file(str(APP), default_timeout=60)
    app.run()
    _install(app, _frame())
    _section(app).set_value("Overview").run()
    app.date_input[0].set_value(EMPTY).run()
    for name in SECTIONS:
        _section(app).set_value(name).run()
        assert not app.exception
        assert app.date_input[0].value == EMPTY
        visible = _visible(app)
        assert EMPTY_DATE_MESSAGE in visible
        assert HIDDEN[name] not in visible
        assert app.radio
    _section(app).set_value("Sales").run()
    app.date_input[0].set_value(JANUARY).run()
    assert EMPTY_DATE_MESSAGE not in _visible(app)
    assert "Sales and profit over time" in _visible(app)
    metrics = {metric.label: str(metric.value) for metric in app.metric}
    assert metrics["Total Sales"] == "$10.00"


def _frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "order_id": ["A", "B"],
            "order_date": pd.to_datetime(["2026-01-05", "2026-03-05"]),
            "ship_date": pd.to_datetime(["2026-01-07", "2026-03-06"]),
            "customer_id": ["C1", "C2"],
            "customer_name": ["Ada", "Bea"],
            "segment": ["Consumer", "Corporate"],
            "country": ["United States", "United States"],
            "region": ["West", "East"],
            "state": ["California", "New York"],
            "city": ["Los Angeles", "New York City"],
            "category": ["Furniture", "Office Supplies"],
            "sub_category": ["Chairs", "Paper"],
            "product_name": ["Chair", "Paper"],
            "sales": [10.0, 30.0],
            "profit": [2.0, 6.0],
            "quantity": [1, 2],
            "discount": [0.0, 0.1],
            "ship_mode": ["Standard", "First"],
        }
    )


def _kpi(model, label: str):
    return next(item for item in (*model.kpis, *getattr(model, "secondary", ())) if item.label == label)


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


def _visible(app: AppTest) -> str:
    chunks = [str(item.value) for item in list(app.markdown) + list(app.info) + list(app.caption)]
    return "\n".join(chunks)


class _Ready:
    def __init__(self, frame: pd.DataFrame) -> None:
        self.ready = True
        self.canonical_frame = frame
        self.valid_count = len(frame)
