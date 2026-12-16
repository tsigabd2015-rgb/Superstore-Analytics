"""Product analytics page calculations and behavior."""

from __future__ import annotations

from tests.optional_sample import optional_cleaned_sample
from datetime import date
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

from dashboard.product_data import build_products, load_products
from dashboard.state import ActiveDataset
from src.analytics.capabilities import detect_capabilities

APP = Path(__file__).resolve().parents[1] / "dashboard" / "app.py"


def _kpi(model, label: str):
    return next(item for item in model.kpis if item.label == label)


def test_category_only_dataset_keeps_product_measures_unavailable() -> None:
    frame = pd.DataFrame({"category": ["Furniture", "Office"], "sales": [10.0, 30.0]})
    before = frame.copy()
    model = build_products(frame, None, None)
    assert _kpi(model, "Total Sales").value == "$40.00"
    assert _kpi(model, "Total Profit").value == "Unavailable"
    assert "not calculated from cost" in (_kpi(model, "Total Profit").note or "")
    assert _kpi(model, "Distinct Products").value == "Unavailable"
    assert _kpi(model, "Number of Categories").value == "2"
    assert _kpi(model, "Loss-Making Products").value == "Unavailable"
    assert model.sales_by_category is not None
    assert set(model.sales_by_category.x) == {"Furniture", "Office"}
    assert model.top_by_sales is None
    assert model.category_csv is not None and "Furniture" in model.category_csv
    assert model.product_csv is None
    assert model.loss_csv is None
    pd.testing.assert_frame_equal(frame, before)


def test_product_name_rankings_and_negative_profit() -> None:
    frame = pd.DataFrame(
        {
            "product_name": ["Chair", "Paper"],
            "sales": [10.0, 20.0],
            "profit": [2.0, -4.0],
        }
    )
    model = build_products(frame, None, None, limit=1)
    assert _kpi(model, "Distinct Products").value == "2"
    assert _kpi(model, "Profit Margin").value == "-6.7%"
    assert _kpi(model, "Loss-Making Products").value == "1"
    assert model.top_by_sales is not None and model.top_by_sales.x == ("Paper",)
    assert model.bottom_by_profit is not None and "Paper" in model.bottom_by_profit.x
    assert list(model.loss_table["product_name"]) == ["Paper"]
    assert model.conflict_csv is None
    assert "product_id and product_name" in (model.conflict_note or "")


def test_product_id_conflicts_are_listed_and_not_merged() -> None:
    frame = pd.DataFrame(
        {
            "product_id": ["P1", "P1", "P2"],
            "product_name": ["Chair", "Stool", "Lamp"],
            "sales": [10.0, 20.0, 5.0],
            "profit": [1.0, 1.0, -3.0],
        }
    )
    before = frame.copy()
    model = build_products(frame, None, None, threshold=0.8)
    assert model.top_by_sales is not None
    assert "P1" in model.top_by_sales.x
    assert "Chair" not in model.top_by_sales.x
    assert "Stool" not in model.top_by_sales.x
    assert model.top_by_sales.note is not None and "not combined" in model.top_by_sales.note
    assert set(model.conflicts["product_name"]) == {"Chair", "Stool"}
    assert "were not merged" in (model.conflict_note or "")
    assert model.conflict_csv is not None and "Stool" in model.conflict_csv
    assert model.pareto is not None
    assert model.products_to_threshold == 1
    assert "not profit contribution" in (model.pareto.note or "")
    assert model.pareto_csv is not None and "cumulative_sales_share" in model.pareto_csv
    assert model.product_csv is not None and "P1" in model.product_csv
    pd.testing.assert_frame_equal(frame, before)


def test_missing_profit_zero_sales_and_pareto_threshold() -> None:
    missing = pd.DataFrame({"product_name": ["Chair", "Paper"], "sales": [5.0, 7.0]})
    missing_model = build_products(missing, None, None)
    assert _kpi(missing_model, "Total Profit").value == "Unavailable"
    assert missing_model.top_by_profit is None
    assert missing_model.loss_csv is None
    assert missing_model.contribution_by_category is None

    zero = pd.DataFrame(
        {
            "product_name": ["A", "B"],
            "category": ["Furniture", "Furniture"],
            "sales": [0.0, 0.0],
            "profit": [1.0, -1.0],
        }
    )
    zero_model = build_products(zero, None, None)
    assert _kpi(zero_model, "Total Sales").value == "$0.00"
    assert _kpi(zero_model, "Profit Margin").value == "Unavailable"
    assert "zero" in (_kpi(zero_model, "Profit Margin").note or "")
    assert zero_model.pareto is None
    assert "undefined" in (zero_model.pareto_note or "")
    assert _kpi(zero_model, "Loss-Making Products").value == "1"

    ranked = pd.DataFrame({"product_name": ["A", "B", "C"], "sales": [50.0, 30.0, 20.0]})
    wide = build_products(ranked, None, None, threshold=0.5)
    assert wide.products_to_threshold == 1
    narrow = build_products(ranked, None, None, threshold=0.8)
    assert narrow.products_to_threshold == 2
    assert narrow.pareto is not None and narrow.pareto.y[0] == 0.5


def test_category_subcategory_and_filters_do_not_change_the_frame() -> None:
    frame = pd.DataFrame(
        {
            "order_date": pd.to_datetime(["2026-01-01", "2026-01-01", "2026-02-01"]),
            "category": ["Furniture", "Furniture", "Office"],
            "sub_category": ["Chairs", "Tables", "Paper"],
            "product_name": ["Chair", "Table", "Paper"],
            "sales": [10.0, 40.0, 30.0],
            "profit": [2.0, -5.0, 4.0],
        }
    )
    before = frame.copy()
    model = build_products(frame, date(2026, 1, 1), date(2026, 2, 1))
    assert model.sales_by_subcategory is not None
    assert "Furniture / Tables" in model.sales_by_subcategory.x
    assert model.bottom_subcategories is not None
    assert "Furniture / Tables" in model.bottom_subcategories.x
    assert model.margin_by_category is not None
    january = build_products(frame, date(2026, 1, 1), date(2026, 1, 31))
    assert _kpi(january, "Total Sales").value == "$50.00"
    assert january.sales_by_category is not None
    assert "Office" not in january.sales_by_category.x
    furniture = build_products(frame, None, None, category="Furniture")
    assert _kpi(furniture, "Total Sales").value == "$50.00"
    assert furniture.sales_by_category is not None
    assert furniture.sales_by_category.x == ("Furniture",)
    assert "Furniture" in (furniture.category_csv or "")
    assert "Paper" not in (furniture.product_csv or "")
    pd.testing.assert_frame_equal(frame, before)


def test_cache_keeps_filters_apart() -> None:
    frame = pd.DataFrame({"category": ["Furniture", "Office"], "product_name": ["Chair", "Paper"], "sales": [10.0, 30.0]})
    cache: dict[str, object] = {"sales|other": "kept"}
    first = load_products(cache, "one", frame, None, None, None, None, 10, 0.8)
    second = load_products(cache, "one", frame, None, None, None, None, 10, 0.8)
    narrowed = load_products(cache, "one", frame, None, None, "Office", None, 10, 0.8)
    assert first is second
    assert _kpi(narrowed, "Total Sales").value == "$30.00"
    assert cache["sales|other"] == "kept"


def test_complete_loss_list_keeps_one_line_and_five_line_products() -> None:
    rows = [{"order_date": "2026-01-08", "product_name": "Tiny", "sales": 12.0, "profit": -6.0}]
    rows.extend(
        {"order_date": "2026-01-09", "product_name": "Chair", "sales": 4.0, "profit": -1.0}
        for _index in range(5)
    )
    rows.append({"order_date": "2026-02-02", "product_name": "Lamp", "sales": 20.0, "profit": -9.0})
    frame = pd.DataFrame(rows)
    frame["order_date"] = pd.to_datetime(frame["order_date"])
    january = build_products(frame, date(2026, 1, 1), date(2026, 1, 31))
    assert list(january.loss_table["product_name"]) == ["Tiny", "Chair"]
    assert int(january.loss_table.loc[january.loss_table["product_name"].eq("Tiny"), "line_count"].iloc[0]) == 1
    assert int(january.loss_table.loc[january.loss_table["product_name"].eq("Chair"), "line_count"].iloc[0]) == 5
    assert "Tiny" in (january.loss_csv or "")
    assert "Chair" in (january.loss_csv or "")
    assert "Lamp" not in (january.loss_csv or "")
    assert _kpi(january, "Loss-Making Products").value == "2"


@optional_cleaned_sample
def test_product_page_empty_state_filters_and_exports() -> None:
    app = AppTest.from_file(str(APP), default_timeout=60)
    app.run()
    _section(app).set_value("Products").run()
    assert not app.exception
    assert app.session_state["active_dataset"].row_count == 9994
    assert not any(button.label == "Open Data Upload" for button in app.button)

    _install(app, pd.DataFrame({"order_date": pd.to_datetime(["2026-01-01"]), "sales": [8.0]}))
    _section(app).set_value("Products").run()
    assert not app.exception
    assert _visible(app, "product_id, product_name, or category")
    assert "Distinct Products" not in {metric.label for metric in app.metric}

    frame = pd.DataFrame(
        {
            "order_date": pd.to_datetime(["2026-01-01", "2026-02-01"]),
            "category": ["Furniture", "Office"],
            "sub_category": ["Chairs", "Paper"],
            "product_id": ["P1", "P2"],
            "product_name": ["Chair", "Paper"],
            "sales": [10.0, 30.0],
            "profit": [2.0, -4.0],
        }
    )
    stored = frame.copy()
    _install(app, frame)
    _section(app).set_value("Products").run()
    assert not app.exception
    metrics = {metric.label: str(metric.value) for metric in app.metric}
    assert metrics["Total Sales"] == "$40.00"
    assert metrics["Distinct Products"] == "2"
    assert metrics["Loss-Making Products"] == "1"
    assert _visible(app, "including products with fewer than 5 order lines")
    assert _visible(app, "Diagnostic comparisons use at least 5 order lines")
    assert _visible(app, "Sales by category")
    assert _visible(app, "Cumulative sales contribution")
    next(box for box in app.selectbox if box.label == "Category").set_value("Office").run()
    assert not app.exception
    metrics = {metric.label: str(metric.value) for metric in app.metric}
    assert metrics["Total Sales"] == "$30.00"
    labels = [button.label for button in app.download_button]
    assert "Download category performance" in labels
    assert "Download product performance" in labels
    assert "Download loss-making products" in labels
    assert "Download Pareto analysis" in labels
    assert "Download identity conflicts" in labels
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
    return any(text in chunk for chunk in chunks)


class _Ready:
    def __init__(self, frame: pd.DataFrame) -> None:
        self.ready = True
        self.canonical_frame = frame
        self.valid_count = len(frame)
