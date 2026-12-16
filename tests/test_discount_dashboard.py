"""Discount analytics page calculations and behavior."""

from __future__ import annotations

from tests.optional_sample import optional_cleaned_sample
from datetime import date
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from dashboard.discount_data import DiscountBandInputError, build_discounts, load_discounts, parse_discount_bands
from dashboard.state import ActiveDataset
from src.analytics.capabilities import detect_capabilities
from src.analytics.discounts import DEFAULT_DISCOUNT_BANDS, DiscountBand

APP = Path(__file__).resolve().parents[1] / "dashboard" / "app.py"


def _shop() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "order_id": ["O1", "O1", "O2", "O3", "O4", "O5", "O6", None],
            "discount": [0.10, 0.10, 0.0, 0.25, 0.50, None, -0.2, 0.05],
            "sales": [50.0, 10.0, 30.0, 20.0, 10.0, 8.0, 4.0, 6.0],
            "profit": [10.0, -2.0, 5.0, -15.0, 1.0, 2.0, 1.0, 1.0],
            "quantity": [2, 1, 1, 1, 1, 1, 1, 1],
            "category": ["Furniture", "Furniture", "Office", "Furniture", "Office", "Furniture", "Office", None],
            "region": ["West", "West", "East", "West", "East", "West", "East", None],
            "segment": ["Consumer", "Consumer", "Corporate", "Consumer", "Home", "Consumer", "Corporate", None],
            "order_date": pd.to_datetime(
                ["2026-01-01", "2026-01-02", "2026-02-01", "2026-02-02", "2026-03-01", "2026-03-02", "2026-03-03", "2026-03-04"]
            ),
        }
    )


def _kpi(model, label: str):
    return next(item for item in model.kpis if item.label == label)


def test_overview_distribution_bands_and_breakdowns() -> None:
    frame = _shop()
    before = frame.copy()
    model = build_discounts(frame, None, None)
    assert _kpi(model, "Total Sales").value == "$138.00"
    assert _kpi(model, "Total Profit").value == "$3.00"
    assert _kpi(model, "Overall Profit Margin").value == "2.2%"
    assert _kpi(model, "Average Discount").value == "0.166667"
    assert _kpi(model, "Median Discount").value == "0.1"
    assert _kpi(model, "Discounted Lines").value == "5"
    assert _kpi(model, "Percentage of Lines Discounted").value == "62.5%"
    assert _kpi(model, "Unique Orders with Discounts").value == "3"
    assert _kpi(model, "Missing Discounts").value == "1"
    assert _kpi(model, "Invalid Discounts").value == "1"
    assert _kpi(model, "Zero-Discount Lines").value == "1"
    assert any("not treated as zero" in note for note in model.notes)
    assert any("caused" in note for note in model.notes)
    assert "0.15" in " ".join(model.notes) and "15" in " ".join(model.notes)
    assert model.distribution_table.set_index("discount").loc[0.0, "sales"] == 30
    assert model.distribution_table.set_index("discount").loc[0.10, "line_count"] == 2
    assert "Very High" in model.omitted_bands
    assert list(model.negative_table["discount_band"]) == ["Moderate"]
    assert set(model.positive_table["discount_band"]) == {"No Discount", "Low", "High"}
    assert model.zero_table.empty
    assert model.missing_sales == 8
    assert model.invalid_sales == 4
    assert model.category_table.set_index(["category", "discount_band"]).loc[("Furniture", "Low"), "sales"] == 60
    assert model.region_table.set_index("region").loc["West", "sales"] == 88
    assert model.segment_table.set_index("segment").loc["Consumer", "sales"] == 88
    assert "0.25" in model.distribution_csv
    assert "0.166666" in model.overview_csv or "0.166667" in model.overview_csv
    assert "Furniture" in model.category_csv
    assert "West" in model.region_csv
    assert "Consumer" in model.segment_csv
    assert "No Discount" in model.default_boundaries
    assert _kpi(model, "Overall Profit Margin").note == (
        "Profit margin = Recorded profit divided by sales on the same lines. "
        "Lines with no recorded profit stay out of both figures and are not treated as zero profit. "
        "A recorded profit of zero remains in the margin. "
        "Total sales can include lines whose profit is missing. Recorded profit does not, "
        "so the margin can cover fewer lines than total sales."
    )
    assert _kpi(model, "Average Discount").note.startswith("Average discount = Unweighted arithmetic mean")
    pd.testing.assert_frame_equal(frame, before)


def test_scale_custom_bands_invalid_values_and_filters() -> None:
    recorded = pd.DataFrame({"discount": [0.15, 15, 0.0], "sales": [10.0, 5.0, 1.0], "profit": [2.0, -3.0, 1.0]})
    scale = build_discounts(recorded, None, None)
    assert set(scale.distribution_table["discount"]) == {0.0, 0.15, 15.0}
    assert "0.15" in scale.distribution_csv and "15.0" in scale.distribution_csv
    bands = scale.band_table.set_index("discount_band")
    assert bands.loc["Low", "sales"] == 10
    assert bands.loc["Unbanded", "sales"] == 5
    assert "Very High" not in bands.index

    invalid = pd.DataFrame({"discount": [0.0, None, -0.2, float("inf")], "sales": [1.0, 2.0, 3.0, 4.0]})
    separated = build_discounts(invalid, None, None)
    assert _kpi(separated, "Zero-Discount Lines").value == "1"
    assert _kpi(separated, "Missing Discounts").value == "1"
    assert _kpi(separated, "Invalid Discounts").value == "2"

    zeros = build_discounts(
        pd.DataFrame({"discount": [0.1, 0.0], "sales": [0.0, 0.0], "profit": [4.0, -4.0]}),
        None,
        None,
    )
    assert _kpi(zeros, "Total Sales").value == "$0.00"
    assert _kpi(zeros, "Overall Profit Margin").value == "Unavailable"
    assert zeros.sales_contribution is None

    custom = (
        DiscountBand("No discount", 0.0, 0.0),
        DiscountBand("To 50", 0.0, 0.5),
        DiscountBand("Above 50", 0.5, None),
    )
    changed = build_discounts(_shop(), None, None, bands=custom)
    assert set(changed.band_table["discount_band"]) == {"No discount", "To 50"}
    assert changed.band_table.set_index("discount_band").loc["To 50", "sales"] == 96
    assert changed.default_boundaries.startswith("No Discount: exactly 0")
    assert "To 50" in changed.applied_boundaries
    with pytest.raises(DiscountBandInputError):
        parse_discount_bands("Wide, 0, 0.2\nOverlap, 0.1, 0.3\n")

    frame = _shop()
    before = frame.copy()
    january = build_discounts(frame, date(2026, 1, 1), date(2026, 1, 31))
    assert _kpi(january, "Total Sales").value == "$60.00"
    furniture = build_discounts(frame, None, None, category="Furniture")
    assert _kpi(furniture, "Total Sales").value == "$88.00"
    west = build_discounts(frame, None, None, region="West")
    assert _kpi(west, "Total Sales").value == "$88.00"
    assert "East" not in set(west.region_table["region"]) if not west.region_table.empty else True
    bare = build_discounts(pd.DataFrame({"discount": [0.2], "sales": [5.0]}), None, None)
    assert _kpi(bare, "Total Profit").value == "Unavailable"
    assert _kpi(bare, "Unique Orders with Discounts").value == "Unavailable"
    assert bare.category_table.empty
    assert bare.positive_table.empty
    many = build_discounts(
        pd.DataFrame({"discount": [index / 100 for index in range(13)], "sales": [1.0] * 13}),
        None,
        None,
    )
    assert many.distribution_grouped
    assert len(many.distribution_table) == 13
    assert "0.12" in many.distribution_csv
    cache: dict[str, object] = {"regions|other": "kept"}
    first = load_discounts(cache, "one", frame, None, None, None, None, DEFAULT_DISCOUNT_BANDS)
    second = load_discounts(cache, "one", frame, None, None, None, None, DEFAULT_DISCOUNT_BANDS)
    assert first is second
    assert cache["regions|other"] == "kept"
    pd.testing.assert_frame_equal(frame, before)


def test_segment_and_product_views_follow_the_date_filter() -> None:
    rows = []
    for index in range(5):
        rows.append(
            {
                "order_id": f"J{index}",
                "order_date": "2026-01-10",
                "product_id": "Chair",
                "product_name": "Chair",
                "segment": "Consumer",
                "discount": 0.4,
                "sales": 20.0,
                "profit": -1.0,
                "quantity": 1,
            }
        )
        rows.append(
            {
                "order_id": f"F{index}",
                "order_date": "2026-02-10",
                "product_id": "Paper",
                "product_name": "Paper",
                "segment": "Corporate",
                "discount": 0.0,
                "sales": 10.0,
                "profit": 4.0,
                "quantity": 2,
            }
        )
    rows.append(
        {
            "order_id": "Z",
            "order_date": "2026-01-11",
            "product_id": "Empty",
            "product_name": "Empty",
            "segment": "Consumer",
            "discount": 0.1,
            "sales": 0.0,
            "profit": 5.0,
            "quantity": 1,
        }
    )
    frame = pd.DataFrame(rows)
    frame["order_date"] = pd.to_datetime(frame["order_date"])
    january = build_discounts(frame, date(2026, 1, 1), date(2026, 1, 31))
    assert january.segment_margin is not None
    assert "Corporate" not in (january.segment_sales.x if january.segment_sales else ())
    assert january.segment_discounted_sales is not None
    assert "Chair" in set(january.product_table["product_id"])
    assert "Paper" not in set(january.product_table["product_id"])
    assert "Empty" not in set(january.product_table["product_id"])
    assert any("Chair" in line and "negative recorded profit" in line for line in january.product_highlights)
    assert "do not show that a discount caused the profit" in (january.segment_note or "")
    assert any("fewer than 5 lines" in item for item in january.explanation.meanings)
    empty = build_discounts(frame, date(2026, 3, 1), date(2026, 3, 31))
    assert any("No order lines fall in the selected dates." in note for note in empty.notes)
    assert empty.segment_sales is None
    assert empty.product_chart is None
    assert empty.product_table is not None and empty.product_table.empty
    assert _kpi(empty, "Overall Profit Margin").value == "Unavailable"


@optional_cleaned_sample
def test_discount_page_empty_state_filters_bands_and_exports() -> None:
    app = AppTest.from_file(str(APP), default_timeout=60)
    app.run()
    _section(app).set_value("Discounts").run()
    assert not app.exception
    assert app.session_state["active_dataset"].row_count == 9994
    assert not any(button.label == "Open Data Upload" for button in app.button)

    _install(app, pd.DataFrame({"order_date": pd.to_datetime(["2026-01-01"]), "sales": [8.0]}))
    _section(app).set_value("Discounts").run()
    assert not app.exception
    assert _visible(app, "discount and sales")
    assert "Total Sales" not in {metric.label for metric in app.metric}

    frame = _shop()
    stored = frame.copy()
    _install(app, frame)
    _section(app).set_value("Discounts").run()
    assert not app.exception
    metrics = {metric.label: str(metric.value) for metric in app.metric}
    assert metrics["Total Sales"] == "$138.00"
    assert metrics["Average Discount"] == "0.166667"
    assert metrics["Missing Discounts"] == "1"
    assert metrics["Invalid Discounts"] == "1"
    assert _visible(app, "0.15")
    assert _visible(app, "caused")
    next(box for box in app.selectbox if box.label == "Category").set_value("Furniture").run()
    assert not app.exception
    metrics = {metric.label: str(metric.value) for metric in app.metric}
    assert metrics["Total Sales"] == "$88.00"
    next(box for box in app.selectbox if box.label == "Category").set_value("All categories").run()
    next(box for box in app.selectbox if box.label == "Region").set_value("West").run()
    assert not app.exception
    metrics = {metric.label: str(metric.value) for metric in app.metric}
    assert metrics["Total Sales"] == "$88.00"
    next(box for box in app.selectbox if box.label == "Region").set_value("All regions").run()
    app.date_input[0].set_value((date(2026, 1, 1), date(2026, 1, 31))).run()
    assert not app.exception
    metrics = {metric.label: str(metric.value) for metric in app.metric}
    assert metrics["Total Sales"] == "$60.00"
    app.date_input[0].set_value((date(2026, 1, 1), date(2026, 3, 4))).run()
    next(box for box in app.selectbox if box.label == "Discount bands").set_value("Custom bands").run()
    app.text_area[0].set_value("Wide, 0, 0.2\nOverlap, 0.1, 0.3\n").run()
    assert not app.exception
    assert any("overlap" in str(item.value).lower() for item in app.error)
    app.text_area[0].set_value("No discount, 0, 0\nTo 50, 0, 0.5\nAbove 50, 0.5,\n").run()
    assert not app.exception
    assert any("To 50" in element.value.to_string() for element in app.dataframe)
    labels = [button.label for button in app.download_button]
    assert "Download discount overview" in labels
    assert "Download discount distribution" in labels
    assert "Download discount-band performance" in labels
    assert "Download discount by category" in labels
    assert "Download discount by region" in labels
    assert "Download discount by customer segment" in labels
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
    chunks.extend(str(item.value) for item in app.error)
    chunks.extend(element.value.to_string() for element in app.dataframe if hasattr(element.value, "to_string"))
    return any(text in chunk for chunk in chunks)


class _Ready:
    def __init__(self, frame: pd.DataFrame) -> None:
        self.ready = True
        self.canonical_frame = frame
        self.valid_count = len(frame)
