"""Session switching between Sample Superstore and one retailer upload."""

from __future__ import annotations

import hashlib
from datetime import date
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from dashboard.canonical_loader import default_cleaned_path, load_canonical_dataset
from dashboard.components.empty_selection import DATE_EMPTY_NOTE
from dashboard.components.filters import dataset_widget_key
from dashboard.components.sidebar import PUBLIC_NAVIGATION
from dashboard.customer_data import build_customers
from dashboard.discount_data import build_discounts
from dashboard.overview_data import build_overview, order_date_bounds
from dashboard.product_data import build_products
from dashboard.region_data import build_regions
from dashboard.sales_data import build_sales
from dashboard.shipping_data import build_shipping
from dashboard.state import (
    DATASET_KIND_RETAILER,
    DATASET_KIND_SAMPLE,
    PENDING_PUBLICATION_KEY,
    ActiveDataset,
    PendingPublication,
    describe_active_dataset,
)
from src.analytics.aggregates import summarise_lines
from src.analytics.capabilities import available_capability_names, detect_capabilities
from src.analytics.discounts import DEFAULT_DISCOUNT_BANDS
from src.data.quality import STATUS_BLOCKED, STATUS_READY, STATUS_REVIEW, validate_retail_quality
from tests.optional_sample import optional_cleaned_sample

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "dashboard" / "app.py"
UPLOAD = b"Order Date,Sales\n2026-02-01,15\n2026-02-10,5\n"


@optional_cleaned_sample
def test_sample_superstore_totals_stay_on_the_cleaned_file() -> None:
    path = default_cleaned_path()
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    dataset = load_canonical_dataset(path)
    totals = summarise_lines(dataset.frame)
    assert dataset.kind == DATASET_KIND_SAMPLE
    assert totals.line_count == 9994
    assert totals.order_count == 5009
    assert totals.sales_total == pytest.approx(2297200.86, abs=0.01)
    assert totals.profit_total == pytest.approx(286397.02, abs=0.01)
    assert totals.profit_margin == pytest.approx(0.125, abs=0.001)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest


def test_indicator_names_the_dataset_and_hides_source_rows() -> None:
    frame = _lines()
    frame["customer_name"] = ["Secret Buyer", "Secret Buyer", "Secret Buyer"]
    dataset = _active(frame, source_name=r"C:\private\sales_2026.xlsx", kind=DATASET_KIND_RETAILER)
    summary = describe_active_dataset(dataset)
    assert summary.title == "Active dataset: Retailer upload — sales_2026.xlsx"
    assert summary.dataset_name == "sales_2026.xlsx"
    assert summary.row_count == 3
    assert summary.column_count == len(frame.columns)
    assert summary.date_range == "02 Jan 2026 – 15 Mar 2026"
    assert summary.dataset_type == "Retailer upload"
    rendered = " ".join(summary.lines())
    assert "Secret Buyer" not in rendered
    assert "Chair" not in rendered
    sample = describe_active_dataset(_active(frame, source_name="superstore_cleaned.csv", kind=DATASET_KIND_SAMPLE))
    assert sample.title == "Active dataset: Sample Superstore"
    assert sample.dataset_type == "Sample Superstore"


def test_retailer_dates_drive_the_filter_and_empty_ranges_stay_blank() -> None:
    frame = _lines()
    assert order_date_bounds(frame) == (date(2026, 1, 2), date(2026, 3, 15))
    assert dataset_widget_key("shared_order_dates", "order_dates", "sample") != dataset_widget_key(
        "shared_order_dates", "order_dates", "retailer"
    )
    full = build_overview(frame, date(2026, 1, 2), date(2026, 3, 15), "month")
    narrow = build_overview(frame, date(2026, 1, 2), date(2026, 1, 2), "month")
    empty = build_overview(frame, date(2026, 1, 3), date(2026, 1, 4), "month")
    assert _kpi(full, "Total Sales").value == "$75.00"
    assert _kpi(narrow, "Total Sales").value == "$50.00"
    assert _kpi(empty, "Total Sales").value == "Unavailable"
    assert any(DATE_EMPTY_NOTE in note for note in empty.notes)
    parsed = validate_retail_quality(
        pd.DataFrame({"Order Date": ["15/03/2026", "01/03/2026"], "Sales": ["10", "5"]}),
        {"Order Date": "order_date", "Sales": "sales"},
        date_format="%d/%m/%Y",
    )
    assert order_date_bounds(parsed.canonical_frame) == (date(2026, 3, 1), date(2026, 3, 15))
    iso = validate_retail_quality(
        pd.DataFrame({"Order Date": ["2026-04-02"], "Sales": ["8"]}),
        {"Order Date": "order_date", "Sales": "sales"},
        date_format="%Y-%m-%d",
    )
    assert order_date_bounds(iso.canonical_frame) == (date(2026, 4, 2), date(2026, 4, 2))


def test_all_seven_builders_use_the_retailer_table() -> None:
    frame = _lines()
    start, end = date(2026, 1, 2), date(2026, 3, 15)
    overview = build_overview(frame, start, end, "month")
    sales = build_sales(frame, start, end, "month", "month")
    products = build_products(frame, start, end, None, None, 10, 0.8)
    customers = build_customers(frame, start, end, None, 10)
    regions = build_regions(frame, start, end, None, None, "country", 10)
    discounts = build_discounts(frame, start, end, None, None, DEFAULT_DISCOUNT_BANDS)
    shipping = build_shipping(frame, start, end, None, None, 5)
    assert _kpi(overview, "Total Sales").value == "$75.00"
    assert _kpi(sales, "Total Sales").value == "$75.00"
    assert _kpi(products, "Total Sales").value == "$75.00"
    assert _kpi(customers, "Total Sales Attributed to Identified Customers").value == "$75.00"
    assert _kpi(regions, "Total Geographic Sales").value == "$75.00"
    assert _kpi(discounts, "Total Sales").value == "$75.00"
    assert _kpi(shipping, "Total Order Lines").value == "3"
    assert _kpi(overview, "Total Orders").value == "2"


def test_missing_optional_fields_stay_unavailable() -> None:
    frame = _lines()[["order_date", "sales"]].copy()
    names = set(available_capability_names(frame))
    assert names == {"sales"}
    reasons = {item.name: item.reason for item in detect_capabilities(frame)}
    assert "customer_id" in reasons["customer"]
    assert "product_id" in reasons["product"]
    assert "discount" in reasons["discount"]
    assert "ship_date" in reasons["shipping"]
    overview = build_overview(frame, date(2026, 1, 2), date(2026, 3, 15), "month")
    assert _kpi(overview, "Total Sales").value == "$75.00"
    assert _kpi(overview, "Total Profit").value == "Unavailable"
    assert "not calculated from cost" in (_kpi(overview, "Total Profit").note or "")
    assert _kpi(overview, "Total Orders").value == "Unavailable"
    partial = frame.copy()
    partial["category"] = ["Furniture", "Furniture", "Furniture"]
    products = build_products(partial, date(2026, 1, 2), date(2026, 3, 15), None, None, 10, 0.8)
    assert _kpi(products, "Total Sales").value == "$75.00"
    assert _kpi(products, "Distinct Products").value == "Unavailable"
    assert _kpi(products, "Number of Categories").value == "1"


def test_canonical_duplicate_warning_matches_at_activation(tmp_path: Path) -> None:
    source = pd.DataFrame(
        {
            "Order Date": ["2026-01-02", "2026-01-02"],
            "Sales": ["10", "10.0"],
            "Notes": ["alpha", "beta"],
        }
    )
    before = source.copy()
    reviewed = validate_retail_quality(source, {"Order Date": "order_date", "Sales": "sales"})
    pd.testing.assert_frame_equal(source, before)
    assert list(source["Notes"]) == ["alpha", "beta"]
    assert reviewed.status == STATUS_REVIEW
    assert [issue.rule_id for issue in reviewed.issues].count("duplicate_line") == 2
    assert len(reviewed.canonical_frame) == 2
    assert float(reviewed.canonical_frame.loc[0, "sales"]) == 10.0
    assert float(reviewed.canonical_frame.loc[1, "sales"]) == 10.0

    distinct = pd.DataFrame(
        {
            "Order Date": ["2026-01-02", "2026-01-03"],
            "Sales": ["10", "12"],
            "Notes": ["alpha", "alpha"],
        }
    )
    distinct_result = validate_retail_quality(distinct, {"Order Date": "order_date", "Sales": "sales"})
    assert "duplicate_line" not in {issue.rule_id for issue in distinct_result.issues}
    assert distinct_result.status == STATUS_READY
    assert len(distinct_result.canonical_frame) == 2

    harness = _harness(tmp_path)
    refused = _probe(
        harness,
        PendingPublication("notes.csv", 2, reviewed.canonical_frame, False, STATUS_READY),
    )
    assert "Warnings must be accepted" in refused["probe"]
    published = _probe(
        harness,
        PendingPublication("notes.csv", 2, reviewed.canonical_frame.copy(), True, STATUS_REVIEW),
    )
    assert published["probe"] == "ok"
    assert published["active_dataset"].row_count == 2
    assert float(published["active_dataset"].frame.loc[0, "sales"]) == 10.0
    assert float(published["active_dataset"].frame.loc[1, "sales"]) == 10.0
    assert "Notes" not in published["active_dataset"].frame.columns


def test_activation_revalidates_before_it_publishes(tmp_path: Path) -> None:
    harness = _harness(tmp_path)
    blocked_frame = pd.DataFrame({"order_date": [pd.NaT], "sales": [4.0], "profit": [-2.0]})
    blocked_before = blocked_frame.copy()
    blocked = _probe(harness, _pending("blocked.csv", blocked_frame, STATUS_READY, True))
    assert "Blocking errors" in blocked["probe"]
    assert blocked.get(PENDING_PUBLICATION_KEY) is not None
    assert "active_dataset" not in blocked or not isinstance(blocked.get("active_dataset"), ActiveDataset)
    pd.testing.assert_frame_equal(blocked_frame, blocked_before)

    warning_frame = pd.DataFrame(
        {"order_date": pd.to_datetime(["2026-05-01"]), "sales": [-5.0], "profit": [-1.0]}
    )
    review = _probe(harness, _pending("review.csv", warning_frame, STATUS_READY, False))
    assert "Warnings must be accepted" in review["probe"]
    assert float(review[PENDING_PUBLICATION_KEY].frame.loc[0, "profit"]) == -1.0

    accepted = _probe(harness, _pending("review.csv", warning_frame, STATUS_REVIEW, True))
    assert accepted["probe"] == "ok"
    assert accepted["active_dataset"].kind == DATASET_KIND_RETAILER
    assert accepted["active_dataset"].row_count == 1
    assert float(accepted["active_dataset"].frame.loc[0, "sales"]) == -5.0
    assert float(accepted["active_dataset"].frame.loc[0, "profit"]) == -1.0
    assert accepted["analytics_cache"] == {}
    assert "kept::shared_order_dates_order_dates_old" not in accepted

    notices = _probe(
        harness,
        _pending(
            "info.csv",
            pd.DataFrame({"order_date": pd.to_datetime(["2026-05-01"]), "sales": [0.0]}),
            STATUS_BLOCKED,
            False,
        ),
    )
    assert notices["probe"] == "ok"
    assert notices["active_dataset"].source_name == "info.csv"
    assert float(notices["active_dataset"].frame.loc[0, "sales"]) == 0.0

    ready = _probe(
        harness,
        _pending(
            "ready.csv",
            pd.DataFrame({"order_date": pd.to_datetime(["2026-05-01"]), "sales": [1.0], "profit": [-3.0]}),
            STATUS_BLOCKED,
            False,
        ),
    )
    assert ready["probe"] == "ok"
    assert float(ready["active_dataset"].frame.loc[0, "profit"]) == -3.0
    assert ready["active_dataset"].row_count == 1


@optional_cleaned_sample
def test_sessions_do_not_share_uploaded_frames() -> None:
    import dashboard.canonical_loader as loader
    import dashboard.state as state

    assert not any(isinstance(value, pd.DataFrame) for value in vars(state).values())
    assert not any(isinstance(value, pd.DataFrame) for value in vars(loader).values())
    left = AppTest.from_file(str(APP), default_timeout=180)
    right = AppTest.from_file(str(APP), default_timeout=180)
    left.run()
    right.run()
    assert not left.exception and not right.exception
    original = float(right.session_state["active_dataset"].frame["sales"].sum())
    left.session_state["active_dataset"].frame.loc[left.session_state["active_dataset"].frame.index[0], "sales"] = -1
    right.run()
    assert float(right.session_state["active_dataset"].frame["sales"].sum()) == pytest.approx(original)
    retailer = _active(_lines()[["order_date", "sales"]].copy(), "sales_2026.csv", DATASET_KIND_RETAILER)
    left.session_state["dataset_kind"] = DATASET_KIND_RETAILER
    left.session_state["active_dataset"] = retailer
    left.run()
    right.run()
    assert left.session_state["active_dataset"].row_count == 3
    assert left.session_state["active_dataset"].source_name == "sales_2026.csv"
    assert right.session_state["active_dataset"].row_count == 9994
    assert right.session_state["active_dataset"].kind == DATASET_KIND_SAMPLE


@optional_cleaned_sample
def test_public_pages_switch_from_sample_to_upload_and_back() -> None:
    path = default_cleaned_path()
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    app = AppTest.from_file(str(APP), default_timeout=180)
    app.run()
    assert not app.exception
    assert app.session_state["active_dataset"].row_count == 9994
    assert _visible(app, "Active dataset: Sample Superstore")
    assert not app.get("file_uploader")
    _click(app, "Upload retailer data")
    app.get("file_uploader")[0].upload("sales_2026.csv", UPLOAD).run()
    assert not app.exception
    _continue(app, 2)
    _click(app, "Validate dataset")
    _continue(app, 2)
    _click(app, "Publish for the next phase")
    assert app.session_state["active_dataset"].kind == DATASET_KIND_RETAILER
    assert app.session_state["active_dataset"].row_count == 2
    assert _visible(app, "Active dataset: Retailer upload — sales_2026.csv")
    assert "Secret" not in _text(app)
    _click(app, "Back to the seven sections")
    metrics = {metric.label: str(metric.value) for metric in app.metric}
    assert metrics["Total Sales"] == "$20.00"
    assert "2014" not in _text(app).split("Total Sales")[0]
    app.session_state["analytics_cache"]["stale"] = "retailer"
    app.session_state["kept::shared_order_dates_order_dates_old"] = (date(2014, 1, 1), date(2014, 1, 2))
    expectations = {
        "Overview": "$20.00",
        "Sales": "$20.00",
        "Products": "Product analytics is unavailable",
        "Customers": "Customer analytics is unavailable",
        "Regions": "Regional analytics is unavailable",
        "Discounts": "Discount analytics is unavailable",
        "Shipping": "Shipping analytics is unavailable",
    }
    for section in PUBLIC_NAVIGATION:
        _navigation(app).set_value(section).run()
        assert not app.exception, section
        assert app.session_state["active_dataset"].source_name == "sales_2026.csv"
        expected = expectations[section]
        if expected.startswith("$"):
            assert {metric.label: str(metric.value) for metric in app.metric}["Total Sales"] == expected
        else:
            assert _visible(app, expected)
            assert not any(str(metric.value) == "0" and "Product" in metric.label for metric in app.metric)
    _click(app, "Restore Sample Superstore")
    assert "stale" not in app.session_state["analytics_cache"]
    assert "kept::shared_order_dates_order_dates_old" not in app.session_state
    assert app.session_state["active_dataset"].kind == DATASET_KIND_SAMPLE
    assert app.session_state["active_dataset"].row_count == 9994
    _navigation(app).set_value("Overview").run()
    assert {metric.label: str(metric.value) for metric in app.metric}["Total Sales"] == "$2,297,200.86"
    assert _visible(app, "Active dataset: Sample Superstore")
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest


def _lines() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "order_id": ["A", "A", "B"],
            "order_date": pd.to_datetime(["2026-01-02", "2026-01-02", "2026-03-15"]),
            "ship_date": pd.to_datetime(["2026-01-04", "2026-01-04", "2026-03-16"]),
            "ship_mode": ["Standard", "Standard", "Second"],
            "customer_id": ["C1", "C1", "C2"],
            "customer_name": ["Ann", "Ann", "Ben"],
            "segment": ["Consumer", "Consumer", "Home"],
            "country": ["US", "US", "US"],
            "city": ["Austin", "Austin", "Boise"],
            "state": ["Texas", "Texas", "Idaho"],
            "region": ["Central", "Central", "West"],
            "product_id": ["P1", "P2", "P1"],
            "category": ["Furniture", "Office", "Furniture"],
            "sub_category": ["Chairs", "Paper", "Chairs"],
            "product_name": ["Chair", "Paper", "Chair"],
            "sales": [40.0, 10.0, 25.0],
            "quantity": [2, 1, 1],
            "discount": [0.0, 0.1, 0.0],
            "profit": [8.0, 2.0, -3.0],
        }
    )


def _active(frame: pd.DataFrame, source_name: str, kind: str) -> ActiveDataset:
    return ActiveDataset(
        dataset_id=kind + source_name,
        source_name=source_name,
        row_count=len(frame),
        column_count=len(frame.columns),
        columns=tuple(frame.columns),
        frame=frame,
        capabilities=detect_capabilities(frame),
        kind=kind,
    )


def _pending(name: str, frame: pd.DataFrame, status: str, accepted: bool) -> PendingPublication:
    return PendingPublication(name, len(frame), frame, accepted, status)


def _harness(tmp_path: Path) -> Path:
    path = tmp_path / "activation_harness.py"
    path.write_text(
        "import sys\n"
        f"sys.path.insert(0, {str(ROOT)!r})\n"
        "import streamlit as st\n"
        "from dashboard.state import DatasetActivationError, activate_pending_publication\n"
        "st.session_state['analytics_cache'] = {'old': 1}\n"
        "st.session_state['kept::shared_order_dates_order_dates_old'] = ('old', 'range')\n"
        "try:\n"
        "    activate_pending_publication()\n"
        "    st.session_state['probe'] = 'ok'\n"
        "except DatasetActivationError as exc:\n"
        "    st.session_state['probe'] = exc.message\n",
        encoding="utf-8",
    )
    return path


def _probe(path: Path, pending: PendingPublication) -> dict[str, object]:
    app = AppTest.from_file(str(path), default_timeout=60)
    app.session_state[PENDING_PUBLICATION_KEY] = pending
    app.run()
    assert not app.exception
    return dict(app.session_state)


def _kpi(model: object, label: str) -> object:
    return next(item for item in model.kpis if item.label == label)  # type: ignore[attr-defined]


def _click(app: AppTest, label: str) -> None:
    next(button for button in app.button if button.label == label).click().run()
    assert not app.exception


def _continue(app: AppTest, times: int) -> None:
    for _ in range(times):
        _click(app, "Continue")


def _navigation(app: AppTest):
    return next(item for item in app.radio if list(item.options)[:2] == ["Overview", "Sales"])


def _visible(app: AppTest, text: str) -> bool:
    return text in _text(app)


def _text(app: AppTest) -> str:
    chunks: list[str] = []
    for group in (app.markdown, app.info, app.warning, app.error, app.success, app.caption):
        chunks.extend(str(item.value) for item in group)
    return "\n".join(chunks)
