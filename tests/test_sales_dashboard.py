"""Sales analytics page calculations and behavior."""

from __future__ import annotations

from tests.optional_sample import optional_cleaned_sample
from datetime import date
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from dashboard.sales_data import PAIRED_MARGIN_EXPLANATION, build_sales, load_sales
from dashboard.state import ActiveDataset
from src.analytics.capabilities import detect_capabilities

APP = Path(__file__).resolve().parents[1] / "dashboard" / "app.py"


def _lines(dates: list[object], sales: list[float], orders: list[str] | None = None) -> pd.DataFrame:
    payload: dict[str, object] = {
        "order_date": pd.to_datetime(dates, format="mixed"),
        "sales": sales,
    }
    if orders is not None:
        payload["order_id"] = orders
    return pd.DataFrame(payload)


def _frame() -> pd.DataFrame:
    return _lines(
        ["2026-01-01 09:00", "2026-01-10", "2026-02-01", None],
        [10.0, 30.0, 20.0, 5.0],
        ["O1", "O1", "O2", "O3"],
    )


def _kpi(model, label: str):
    return next(item for item in model.kpis if item.label == label)


def _full(frame: pd.DataFrame | None = None, period: str = "month", growth: str = "month"):
    source = _frame() if frame is None else frame
    start, end = date(2026, 1, 1), date(2026, 2, 1)
    if "order_date" in source.columns and source["order_date"].notna().any():
        observed = source["order_date"].dropna()
        start = observed.min().date()
        end = observed.max().date()
    return build_sales(source, start, end, period, growth)


def test_kpis_use_orders_and_dated_sales() -> None:
    frame = _frame()
    before = frame.copy()
    model = _full(frame)
    assert _kpi(model, "Total Sales").value == "$60.00"
    assert _kpi(model, "Unique Orders").value == "2"
    assert _kpi(model, "Average Order Value").value == "$30.00"
    assert _kpi(model, "Average Order Value").note == "Average order value = Total sales / Distinct orders."
    assert _kpi(model, "Average Daily Sales").value == "$20.00"
    assert _kpi(model, "Total Order Lines").value == "3"
    assert _kpi(model, "Distinct transaction dates").value == "3"
    assert any("no order date" in note for note in model.notes)
    pd.testing.assert_frame_equal(frame, before)


def test_orders_stay_unavailable_without_order_id() -> None:
    frame = _lines(["2026-01-01", "2026-01-02"], [5.0, 7.0])
    model = _full(frame)
    assert _kpi(model, "Total Sales").value == "$12.00"
    assert _kpi(model, "Unique Orders").value == "Unavailable"
    assert "not counted as orders" in (_kpi(model, "Unique Orders").note or "")
    assert _kpi(model, "Average Order Value").value == "Unavailable"
    assert _kpi(model, "Total Order Lines").value == "2"


def test_time_grains_list_only_observed_periods() -> None:
    frame = _frame()
    daily = _full(frame, "day")
    monthly = _full(frame, "month")
    quarterly = _full(frame, "quarter")
    yearly = _full(frame, "year")
    assert daily.trend is not None and daily.trend.x == ("2026-01-01", "2026-01-10", "2026-02-01")
    assert daily.trend.y == (10.0, 30.0, 20.0)
    assert "Orders: 1" in daily.trend.hover[0]
    assert monthly.trend is not None and monthly.trend.title == "Monthly sales"
    assert monthly.trend.x == ("2026-01", "2026-02")
    assert quarterly.trend is not None and quarterly.trend.x == ("2026-Q1",)
    assert yearly.trend is not None and yearly.trend.x == ("2026",)
    assert "Partial calendar year" in yearly.trend.hover[0]
    assert "Orders in all 12 months do not make a year complete." in (yearly.trend.note or "")
    assert "2026-01-02" not in daily.trend.x
    assert "Missing periods are not added." in (monthly.trend.note or "")


def test_growth_omits_a_missing_previous_period_and_a_zero_denominator() -> None:
    missing = _lines(["2026-01-15", "2026-03-15"], [40.0, 50.0], ["A", "B"])
    missing_model = _full(missing)
    march = next(point for point in missing_model.growth_points if point.period == "2026-03")
    assert march.growth is None
    assert march.absolute_change is None
    assert "no recorded sales" in (march.note or "")
    assert missing_model.growth is None or "2026-03" not in missing_model.growth.x

    zero = _lines(["2026-01-15", "2026-02-15"], [0.0, 10.0], ["A", "B"])
    zero_model = _full(zero)
    february = next(point for point in zero_model.growth_points if point.period == "2026-02")
    assert february.growth is None
    assert "zero" in (february.note or "")
    assert zero_model.growth is None or "2026-02" not in zero_model.growth.x
    january = next(point for point in zero_model.growth_points if point.period == "2026-01")
    assert january.growth is None


def test_growth_shows_percent_and_sales_change() -> None:
    frame = _frame()
    model = _full(frame)
    february = next(point for point in model.growth_points if point.period == "2026-02")
    assert february.growth == -0.5
    assert february.absolute_change == -20.0
    assert model.growth is not None
    assert model.growth.y_format == "percent"
    assert model.growth.y == (-0.5,)
    assert "Sales change: -$20.00" in model.growth.hover[0]
    quarterly = _full(frame, growth="quarter")
    assert quarterly.growth_points[0].growth is None
    yearly = _full(frame, growth="year")
    assert yearly.growth_points[0].period == "2026"
    assert yearly.growth_points[0].growth is None


def test_seasonality_pools_the_same_calendar_month() -> None:
    frame = _lines(
        ["2025-01-10", "2026-01-10", "2026-02-10"],
        [10.0, 30.0, 20.0],
        ["A", "B", "C"],
    )
    model = _full(frame)
    assert model.calendar_month is not None
    assert model.calendar_month.x == ("January", "February")
    assert model.calendar_month.y == (20.0, 20.0)
    assert "not the chronological monthly trend" in (model.calendar_month.note or "")
    assert "Years: 2" in model.calendar_month.hover[0]
    assert model.calendar_quarter is not None
    assert model.calendar_quarter.x == ("Q1",)
    assert model.trend is not None
    assert model.trend.x == ("2025-01", "2026-01", "2026-02")


def test_extremes_need_two_recorded_periods() -> None:
    frame = _frame()
    model = _full(frame)
    visible = {item.label: item.period for item in model.extremes if item.visible}
    assert visible["Highest-sales month"] == "2026-01"
    assert visible["Lowest-sales month"] == "2026-02"
    assert "Highest-sales year" not in visible
    assert "Lowest-sales year" not in visible
    assert model.extreme_note is not None and "Only one year" in model.extreme_note

    single = _lines(["2026-03-01", "2026-03-01"], [4.0, 6.0], ["A", "A"])
    single_model = _full(single)
    assert single_model.kpis
    assert _kpi(single_model, "Total Sales").value == "$10.00"
    assert _kpi(single_model, "Distinct transaction dates").value == "1"
    assert not any(item.visible for item in single_model.extremes)
    assert single_model.extreme_note is not None and "Only one month" in single_model.extreme_note


def test_date_filter_changes_every_result_and_export() -> None:
    frame = _frame()
    before = frame.copy()
    january = build_sales(frame, date(2026, 1, 1), date(2026, 1, 31), "day")
    assert _kpi(january, "Total Sales").value == "$40.00"
    assert _kpi(january, "Unique Orders").value == "1"
    assert january.trend is not None
    assert january.trend.x == ("2026-01-01", "2026-01-10")
    assert "2026-02" not in january.period_csv
    assert "Total Sales" in january.summary_csv
    assert "40.00" in january.summary_csv
    assert "2026-01-01" in january.period_csv
    pd.testing.assert_frame_equal(frame, before)


def test_cache_keeps_dataset_range_and_grain_apart() -> None:
    frame = _frame()
    before = frame.copy()
    cache: dict[str, object] = {"overview|other": "kept"}
    start, end = date(2026, 1, 1), date(2026, 2, 1)
    first = load_sales(cache, "one", frame, start, end, "month", "month")
    second = load_sales(cache, "one", frame, start, end, "month", "month")
    daily = load_sales(cache, "one", frame, start, end, "day", "month")
    narrowed = load_sales(cache, "one", frame, date(2026, 2, 1), date(2026, 2, 1), "month", "month")
    assert first is second
    assert daily is not first
    assert _kpi(narrowed, "Total Sales").value == "$20.00"
    assert cache["overview|other"] == "kept"
    assert len(cache) == 4
    pd.testing.assert_frame_equal(frame, before)


def _comparison(model, title: str):
    return next(item for item in model.comparisons if item.title == title)


def test_comparisons_follow_the_selected_dates_and_withhold_zero_sales_margins() -> None:
    rows: list[dict[str, object]] = []
    for index in range(5):
        rows.append(
            {
                "order_id": f"W{index}",
                "order_date": "2026-01-05",
                "region": "West",
                "category": "Furniture",
                "segment": "Consumer",
                "sales": 20.0,
                "profit": 2.0,
            }
        )
        rows.append(
            {
                "order_id": f"E{index}",
                "order_date": "2026-01-08",
                "region": "East",
                "category": "Office",
                "segment": "Corporate",
                "sales": 10.0,
                "profit": 5.0,
            }
        )
    rows.append(
        {
            "order_id": "Z",
            "order_date": "2026-01-09",
            "region": "West",
            "category": "Supplies",
            "segment": "Home Office",
            "sales": 0.0,
            "profit": 9.0,
        }
    )
    rows.append(
        {
            "order_id": "FEB",
            "order_date": "2026-02-02",
            "region": "South",
            "category": "Office",
            "segment": "Consumer",
            "sales": 500.0,
            "profit": 1.0,
        }
    )
    frame = pd.DataFrame(rows)
    frame["order_date"] = pd.to_datetime(frame["order_date"])
    january = build_sales(frame, date(2026, 1, 1), date(2026, 1, 31), "month")
    regions = _comparison(january, "Sales by region")
    categories = _comparison(january, "Sales by category")
    segments = _comparison(january, "Sales by customer segment")
    assert regions.sales_chart is not None and regions.sales_chart.y_secondary
    assert set(regions.sales_chart.x) == {"West", "East"}
    assert "West" in " ".join(regions.highlights)
    assert "East" in " ".join(regions.highlights)
    assert "South" not in regions.csv_text
    assert categories.share_chart is not None
    assert set(categories.share_chart.x) == {"Furniture", "Office", "Supplies"}
    assert categories.margin_chart is not None
    margins = dict(zip(categories.margin_chart.x, categories.margin_chart.y, strict=True))
    assert "Supplies" not in margins
    assert margins["Office"] == pytest.approx(0.5)
    assert margins["Furniture"] == pytest.approx(0.1)
    assert segments.extra_chart is not None
    order_values = dict(zip(segments.extra_chart.x, segments.extra_chart.y, strict=True))
    assert order_values["Consumer"] == pytest.approx(20.0)
    assert order_values["Corporate"] == pytest.approx(10.0)
    assert order_values["Home Office"] == pytest.approx(0.0)
    assert "Home Office" not in (segments.margin_chart.x if segments.margin_chart is not None else ())
    assert any("Furniture" in item for item in january.explanation.investigations)
    assert not any("South" in item for item in january.explanation.facts)
    unlabeled = frame.iloc[0:1].copy()
    unlabeled["region"] = pd.NA
    unlabeled["category"] = pd.NA
    unlabeled["segment"] = pd.NA
    blank = build_sales(unlabeled, date(2026, 1, 1), date(2026, 1, 31), "month")
    for title in ("Sales by region", "Sales by category", "Sales by customer segment"):
        missing = _comparison(blank, title)
        assert missing.sales_chart is not None
        assert missing.sales_chart.x == ("Unlabelled (missing)",)
        assert missing.sales_chart.y == pytest.approx((20.0,))
        assert "Unlabelled (missing)" in missing.csv_text
        assert "headline totals" in (missing.note or "")
        assert PAIRED_MARGIN_EXPLANATION in (missing.margin_chart.note if missing.margin_chart is not None else "")
    assert _comparison(blank, "Sales by category").display_table["Name"].tolist() == ["Unlabelled (missing)"]
    assert _comparison(blank, "Sales by customer segment").extra_chart is not None
    small = build_sales(frame.iloc[0:1], date(2026, 1, 1), date(2026, 1, 31), "month")
    assert "not compared" in " ".join(_comparison(small, "Sales by region").highlights)
    assert small.explanation.investigations == ()
    assert PAIRED_MARGIN_EXPLANATION in " ".join(_comparison(january, "Sales by category").highlights)


def test_missing_group_labels_stay_visible_and_are_not_double_counted() -> None:
    mixed = pd.DataFrame(
        {
            "order_id": ["A", "B", "C", "D"],
            "order_date": pd.to_datetime(["2026-01-05", "2026-01-06", "2026-01-07", "2026-01-08"]),
            "region": ["West", "West", None, None],
            "category": ["Furniture", None, "Furniture", None],
            "segment": ["Consumer", None, "Consumer", None],
            "sales": [10.0, 5.0, 20.0, 7.0],
            "profit": [2.0, 1.0, None, 3.0],
        }
    )
    model = build_sales(mixed, date(2026, 1, 1), date(2026, 1, 31), "month")
    selected = 42.0
    for title, named in (
        ("Sales by region", {"West"}),
        ("Sales by category", {"Furniture"}),
        ("Sales by customer segment", {"Consumer"}),
    ):
        comparison = _comparison(model, title)
        assert comparison.sales_chart is not None
        labels = comparison.sales_chart.x
        assert "Unlabelled (missing)" in labels
        assert set(named).issubset(set(labels))
        assert labels.count("Unlabelled (missing)") == 1
        assert sum(comparison.sales_chart.y) == pytest.approx(selected)
        assert "Unlabelled (missing)" in comparison.csv_text
        assert comparison.csv_text.count("Unlabelled (missing)") == 1
        assert "headline totals" in (comparison.note or "")
        assert "remainder stays" not in (comparison.note or "")
    regions = _comparison(model, "Sales by region")
    assert dict(zip(regions.sales_chart.x, regions.sales_chart.y, strict=True))["West"] == pytest.approx(15.0)
    assert dict(zip(regions.sales_chart.x, regions.sales_chart.y, strict=True))["Unlabelled (missing)"] == pytest.approx(27.0)
    categories = _comparison(model, "Sales by category")
    category_sales = dict(zip(categories.sales_chart.x, categories.sales_chart.y, strict=True))
    assert category_sales["Furniture"] == pytest.approx(30.0)
    assert category_sales["Unlabelled (missing)"] == pytest.approx(12.0)
    collided = mixed.copy()
    collided["category"] = ["Unlabelled (missing)", "Unlabelled (missing)", None, "Office"]
    collision = build_sales(collided, date(2026, 1, 1), date(2026, 1, 31), "month")
    category_labels = _comparison(collision, "Sales by category").sales_chart.x
    assert "Unlabelled (missing)" in category_labels
    assert "Unlabelled (missing) — not a recorded name" in category_labels
    assert sum(_comparison(collision, "Sales by category").sales_chart.y) == pytest.approx(selected)


def test_empty_date_range_has_no_trends_growth_or_comparisons() -> None:
    frame = _lines(["2026-01-01", "2026-02-01"], [10.0, 20.0], ["A", "B"])
    frame["profit"] = [1.0, 4.0]
    frame["region"] = ["West", "East"]
    frame["category"] = ["Furniture", "Office"]
    frame["segment"] = ["Consumer", "Corporate"]
    empty = build_sales(frame, date(2026, 3, 1), date(2026, 3, 31), "month")
    assert any("No order lines fall in the selected dates." in note for note in empty.notes)
    assert "01 Mar 2026" in empty.notes[0]
    assert "31 Mar 2026" in empty.notes[0]
    assert _kpi(empty, "Total Sales").value == "Unavailable"
    assert _kpi(empty, "Profit Margin").value == "Unavailable"
    assert empty.trend is None
    assert empty.growth is None
    assert empty.profit_trend is None
    assert empty.calendar_month is None
    assert empty.calendar_quarter is None
    assert all(item.sales_chart is None and item.margin_chart is None for item in empty.comparisons)
    assert empty.explanation.empty or not empty.explanation.facts


def test_one_order_line_keeps_that_line_and_hides_growth() -> None:
    frame = _lines(["2026-01-15"], [12.0], ["A"])
    frame["profit"] = [3.0]
    model = build_sales(frame, date(2026, 1, 1), date(2026, 1, 31), "month")
    assert _kpi(model, "Total Sales").value == "$12.00"
    assert _kpi(model, "Profit Margin").value == "25.0%"
    assert model.trend is not None
    assert model.trend.y == (12.0,)
    assert model.growth is None
    assert model.calendar_month is not None
    assert model.calendar_month.y == (12.0,)
    assert not any("No order lines fall in the selected dates." in note for note in model.notes)


def test_recorded_history_is_unchanged_by_the_empty_range_guard() -> None:
    model = _full()
    assert _kpi(model, "Total Sales").value == "$60.00"
    assert _kpi(model, "Unique Orders").value == "2"
    assert model.trend is not None
    assert model.trend.x == ("2026-01", "2026-02")
    assert model.trend.y == (40.0, 20.0)
    assert model.calendar_month is not None
    assert model.calendar_month.x == ("January", "February")
    assert model.growth is not None
    assert model.growth.y == (-0.5,)


def test_missing_dates_stay_outside_the_selected_range() -> None:
    frame = pd.DataFrame(
        {
            "order_id": ["A", "B", "C"],
            "order_date": pd.to_datetime(["2026-01-05", None, "not-a-date"], format="mixed", errors="coerce"),
            "sales": [8.0, 100.0, 50.0],
            "profit": [2.0, 1.0, 1.0],
        }
    )
    selected = build_sales(frame, date(2026, 1, 1), date(2026, 1, 31), "month")
    assert _kpi(selected, "Total Sales").value == "$8.00"
    assert _kpi(selected, "Profit Margin").value == "25.0%"
    assert selected.trend is not None
    assert selected.trend.y == (8.0,)
    undated = build_sales(frame.iloc[1:], date(2026, 1, 1), date(2026, 1, 31), "month")
    assert undated.trend is None
    assert undated.calendar_month is None
    assert any("No order lines fall in the selected dates." in note for note in undated.notes)


@optional_cleaned_sample
def test_sales_page_empty_state_filter_and_export() -> None:
    app = AppTest.from_file(str(APP), default_timeout=60)
    app.run()
    _section(app).set_value("Sales").run()
    assert not app.exception
    assert app.session_state["active_dataset"].row_count == 9994
    assert not any(button.label == "Open Data Upload" for button in app.button)

    frame = pd.DataFrame({"order_date": pd.to_datetime(["2026-01-01"])})
    _install(app, frame)
    _section(app).set_value("Sales").run()
    assert not app.exception
    assert _visible(app, "order_date and sales")
    assert "Total Sales" not in {metric.label for metric in app.metric}

    _install(app, _frame())
    _section(app).set_value("Sales").run()
    assert not app.exception
    metrics = {metric.label: str(metric.value) for metric in app.metric}
    assert metrics["Total Sales"] == "$60.00"
    assert metrics["Average Daily Sales"] == "$20.00"
    assert _visible(app, "Monthly sales")
    stored = app.session_state["active_dataset"].frame.copy()
    app.date_input[0].set_value((date(2026, 2, 1), date(2026, 2, 1))).run()
    assert not app.exception
    metrics = {metric.label: str(metric.value) for metric in app.metric}
    assert metrics["Total Sales"] == "$20.00"
    labels = [button.label for button in app.download_button]
    assert "Download sales summary" in labels
    assert "Download monthly sales" in labels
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
    chunks = [str(item.value) for item in list(app.markdown) + list(app.info) + list(app.caption)]
    return any(text in chunk for chunk in chunks)


class _Ready:
    def __init__(self, frame: pd.DataFrame) -> None:
        self.ready = True
        self.canonical_frame = frame
        self.valid_count = len(frame)
