"""Regional analytics page calculations and behavior."""

from __future__ import annotations

from tests.optional_sample import optional_cleaned_sample
from datetime import date
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from dashboard.region_data import build_regions, load_regions, region_filter_options
from dashboard.state import ActiveDataset
from src.analytics.capabilities import detect_capabilities

APP = Path(__file__).resolve().parents[1] / "dashboard" / "app.py"


def _shop() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "order_id": ["O1", "O1", "O2", "O3", "O4", "O5", "O5", "O6"],
            "country": ["US", "US", "US", "Canada", "US", "US", "Canada", None],
            "region": ["West", "West", "East", "West", "West", "West", "West", None],
            "state": ["Oregon", "Oregon", "Maine", "Ontario", "Oregon", "Oregon", "Ontario", None],
            "city": ["Portland", "Portland", "Portland", "Toronto", None, "Portland", "Toronto", None],
            "order_date": pd.to_datetime(
                ["2026-01-01", "2026-01-01", "2026-02-01", "2026-02-15", "2026-03-01", "2026-03-01", "2026-03-01", "2026-03-15"]
            ),
            "sales": [100.0, 10.0, 30.0, 40.0, 8.0, 20.0, 5.0, 7.0],
            "profit": [50.0, 0.0, -10.0, 8.0, 2.0, 4.0, 1.0, 1.0],
            "quantity": [2, 1, 1, 1, 1, 1, 1, 1],
        }
    )


def _kpi(model, label: str):
    return next(item for item in model.kpis if item.label == label)


def test_recorded_names_same_cities_missing_values_and_contribution() -> None:
    frame = _shop()
    before = frame.copy()
    model = build_regions(frame, None, None, level="city", limit=5)
    assert _kpi(model, "Total Geographic Sales").value == "$220.00"
    assert _kpi(model, "Total Geographic Profit").value == "$56.00"
    assert _kpi(model, "Overall Profit Margin").value == "25.5%"
    assert _kpi(model, "Countries").value == "2"
    assert _kpi(model, "Regions").value == "2"
    assert _kpi(model, "States/Administrative Areas").value == "3"
    assert _kpi(model, "Cities").value == "2"
    assert "Distinct city names" in (_kpi(model, "Cities").note or "")
    assert "city and state" in (_kpi(model, "Cities").note or "")
    assert _kpi(model, "Sales with Missing Geographic Information").value == "$15.00"
    assert any("not verified real-world locations" in note for note in model.notes)
    assert any("not a place" in note for note in model.notes)
    assert any("above 100%" in note for note in model.notes)
    cities = model.performance_table
    portland = cities.loc[cities["city"].eq("Portland")]
    assert set(portland["state"]) == {"Oregon", "Maine"}
    assert float(portland.loc[portland["state"].eq("Oregon"), "sales"].iloc[0]) == 130
    assert float(portland.loc[portland["state"].eq("Maine"), "profit"].iloc[0]) == -10
    assert model.top_by_sales is not None and "Oregon" in model.top_by_sales.x[-1]
    assert model.bottom_by_sales is not None and "Maine" in model.bottom_by_sales.x[-1]
    assert model.top_by_profit is not None and "Oregon" in model.top_by_profit.x[-1]
    assert list(model.loss_table["state"]) == ["Maine"]
    assert "Maine" in (model.loss_csv or "")
    assert model.cumulative is not None
    country = build_regions(frame, None, None, level="country")
    assert country.contribution_csv.splitlines()[1].startswith("US,")
    assert float(country.performance_table.set_index("country").loc["US", "cumulative_sales_share"]) == 168 / 220
    coverage = country.reconciliation.set_index("level")
    assert float(coverage.loc["country", "named_sales"]) == 213
    assert float(coverage.loc["country", "missing_sales"]) == 7
    assert float(coverage.loc["country", "coverage"]) == 213 / 220
    assert "map is not drawn" in " ".join(model.notes)
    assert "US" in (model.country_csv or "")
    assert "Portland" in (model.city_csv or "")
    assert "Oregon" in (model.state_csv or "")
    assert "West" in (model.region_csv or "")
    pd.testing.assert_frame_equal(frame, before)


def test_country_only_region_only_and_state_area() -> None:
    countries = build_regions(
        pd.DataFrame({"country": ["US", "Canada", "US"], "sales": [10.0, 5.0, 1.0]}),
        None,
        None,
        level="country",
    )
    assert _kpi(countries, "Countries").value == "2"
    assert _kpi(countries, "Regions").value == "Unavailable"
    assert _kpi(countries, "States/Administrative Areas").value == "Unavailable"
    assert _kpi(countries, "Cities").value == "Unavailable"
    assert countries.region_csv is None
    assert "US" in countries.selected_csv

    regions = build_regions(pd.DataFrame({"region": ["West", "West", "East"], "sales": [4.0, 2.0, 1.0]}), None, None, level="region")
    assert _kpi(regions, "Regions").value == "2"
    assert _kpi(regions, "Countries").value == "Unavailable"
    assert any("region alone" in note for note in regions.notes)
    assert regions.country_csv is None

    states = build_regions(
        pd.DataFrame({"state": ["Ontario", "Oregon"], "sales": [5.0, 9.0], "profit": [-1.0, 2.0]}),
        None,
        None,
        level="state",
    )
    assert any("not assumed to be a US state" in note for note in states.notes)
    assert list(states.loss_table["state"]) == ["Ontario"]
    assert _kpi(states, "States/Administrative Areas").value == "2"


def test_filters_zero_sales_and_cache() -> None:
    frame = _shop()
    before = frame.copy()
    january = build_regions(frame, date(2026, 1, 1), date(2026, 1, 31), level="country")
    assert _kpi(january, "Total Geographic Sales").value == "$110.00"
    assert _kpi(january, "Countries").value == "1"
    canada = build_regions(frame, None, None, country="Canada", level="city")
    assert _kpi(canada, "Total Geographic Sales").value == "$45.00"
    assert set(canada.performance_table["city"]) == {"Toronto"}
    united = build_regions(frame, None, None, country="US", level="city")
    assert set(united.performance_table.loc[united.performance_table["city"].eq("Portland"), "state"]) == {"Oregon", "Maine"}
    token = next(token for label, token in region_filter_options(frame, None, None, None) if label == "Canada · West")
    west = build_regions(frame, None, None, region_token=token, level="region")
    assert _kpi(west, "Total Geographic Sales").value == "$45.00"
    assert any("Canada · West" in note for note in west.notes)
    zeros = build_regions(
        pd.DataFrame({"city": ["A", "B"], "sales": [0.0, 0.0], "profit": [1.0, -1.0]}),
        None,
        None,
        level="city",
    )
    assert _kpi(zeros, "Total Geographic Sales").value == "$0.00"
    assert _kpi(zeros, "Overall Profit Margin").value == "Unavailable"
    assert any("total sales are zero" in note for note in zeros.notes)
    assert zeros.cumulative is None
    cache: dict[str, object] = {"customers|other": "kept"}
    first = load_regions(cache, "one", frame, None, None, None, None, "country", 10)
    second = load_regions(cache, "one", frame, None, None, None, None, "country", 10)
    assert first is second
    assert cache["customers|other"] == "kept"
    pd.testing.assert_frame_equal(frame, before)


def test_diagnostics_separate_losses_weak_margins_and_small_groups() -> None:
    rows: list[dict[str, object]] = []
    for index in range(6):
        rows.append(
            {
                "order_id": f"W{index}",
                "order_date": "2026-01-10",
                "region": "West",
                "state": "California",
                "city": "Los Angeles",
                "sales": 20.0,
                "profit": -2.0,
            }
        )
        rows.append(
            {
                "order_id": f"E{index}",
                "order_date": "2026-01-12",
                "region": "East",
                "state": "New York",
                "city": "New York City",
                "sales": 40.0,
                "profit": 20.0,
            }
        )
        rows.append(
            {
                "order_id": f"C{index}",
                "order_date": "2026-01-14",
                "region": "Central",
                "state": "Illinois",
                "city": "Chicago",
                "sales": 40.0,
                "profit": 2.0,
            }
        )
    rows.append(
        {
            "order_id": "T",
            "order_date": "2026-01-13",
            "region": "North",
            "state": "Oregon",
            "city": "Tiny",
            "sales": 9.0,
            "profit": -3.0,
        }
    )
    rows.append(
        {
            "order_id": "F",
            "order_date": "2026-02-02",
            "region": "South",
            "state": "Texas",
            "city": "Houston",
            "sales": 500.0,
            "profit": 20.0,
        }
    )
    frame = pd.DataFrame(rows)
    frame["order_date"] = pd.to_datetime(frame["order_date"])
    january = build_regions(frame, date(2026, 1, 1), date(2026, 1, 31), level="region")
    table = january.diagnostic_table
    assert table is not None
    regions = table.loc[table["level"].eq("region")]
    assert set(regions.loc[regions["role"].eq("Negative profit"), "location"]) == {"West"}
    assert set(regions.loc[regions["role"].eq("Weak margin"), "location"]) == {"Central"}
    assert set(regions.loc[regions["role"].eq("Stronger comparison"), "location"]) == {"East"}
    west = regions.loc[regions["location"].eq("West")].iloc[0]
    assert west["sales"] == 120
    assert west["profit"] == -12
    assert west["line_count"] == 6
    assert west["order_count"] == 6
    assert west["profit_margin"] == pytest.approx(-12 / 120)
    states = table.loc[table["level"].eq("state")]
    assert "West · California" in set(states.loc[states["role"].eq("Negative profit"), "location"])
    assert "Central · Illinois" in set(states.loc[states["role"].eq("Weak margin"), "location"])
    cities = table.loc[table["level"].eq("city")]
    assert "West · California · Los Angeles" in set(cities.loc[cities["role"].eq("Negative profit"), "location"])
    assert "Central · Illinois · Chicago" in set(cities.loc[cities["role"].eq("Weak margin"), "location"])
    assert "East · New York · New York City" in set(cities.loc[cities["role"].eq("Stronger comparison"), "location"])
    assert "Tiny" not in set(table["location"])
    assert "South" not in set(table["location"])
    assert "Houston" not in january.diagnostic_csv
    assert "Weak margin" in january.diagnostic_csv
    assert any("negative recorded profit" in line.lower() for line in january.diagnostic_highlights)
    assert any("does not identify a cause" in line for line in january.diagnostic_highlights)
    assert "They do not identify a cause." in (january.diagnostic_note or "")
    assert any("fewer than 5 lines" in item for item in january.explanation.meanings)
    assert any("Central" in item and "margin of" in item for item in january.explanation.facts)
    assert any("not the same as a positive margin" in item for item in january.explanation.meanings)
    empty = build_regions(frame, date(2026, 4, 1), date(2026, 4, 30), level="region")
    assert any("No order lines fall in the selected dates." in note for note in empty.notes)
    assert empty.diagnostic_table is not None and empty.diagnostic_table.empty
    assert empty.top_by_sales is None
    missing_profit = build_regions(
        pd.DataFrame({"region": ["West"] * 6 + ["East"] * 6, "sales": [10.0] * 12}),
        None,
        None,
        level="region",
    )
    assert missing_profit.diagnostic_csv is None
    assert "not calculated from cost" in (missing_profit.diagnostic_note or "")
    zeros = build_regions(
        pd.DataFrame(
            {
                "region": ["West"] * 6 + ["East"] * 6,
                "sales": [0.0] * 12,
                "profit": [-1.0] * 6 + [1.0] * 6,
            }
        ),
        None,
        None,
        level="region",
    )
    assert _kpi(zeros, "Overall Profit Margin").value == "Unavailable"
    west = zeros.diagnostic_table
    assert west is not None
    negative = west.loc[west["role"].eq("Negative profit")]
    assert set(negative["location"]) == {"West"}
    assert negative["profit_margin"].isna().all()


def test_complete_loss_list_keeps_small_locations_out_of_diagnostics() -> None:
    rows = [
        {
            "order_date": "2026-01-08",
            "country": "US",
            "region": "West",
            "state": "Oregon",
            "city": "Tiny",
            "sales": 12.0,
            "profit": -6.0,
        }
    ]
    rows.extend(
        {
            "order_date": "2026-01-09",
            "country": "US",
            "region": "West",
            "state": "California",
            "city": "Los Angeles",
            "sales": 4.0,
            "profit": -1.0,
        }
        for _index in range(5)
    )
    rows.extend(
        {
            "order_date": "2026-01-10",
            "country": "US",
            "region": "East",
            "state": "New York",
            "city": "New York City",
            "sales": 10.0,
            "profit": 4.0,
        }
        for _index in range(5)
    )
    rows.append(
        {
            "order_date": "2026-02-02",
            "country": "US",
            "region": "South",
            "state": "Texas",
            "city": "Houston",
            "sales": 20.0,
            "profit": -9.0,
        }
    )
    frame = pd.DataFrame(rows)
    frame["order_date"] = pd.to_datetime(frame["order_date"])
    january = build_regions(frame, date(2026, 1, 1), date(2026, 1, 31), level="city")
    assert set(january.loss_table["city"]) == {"Tiny", "Los Angeles"}
    assert "Houston" not in (january.loss_csv or "")
    assert "Tiny" in (january.loss_csv or "")
    assert "Los Angeles" in (january.loss_csv or "")
    assert january.diagnostic_table is not None
    assert not january.diagnostic_table["location"].astype(str).str.contains("Tiny").any()
    negative = january.diagnostic_table.loc[january.diagnostic_table["role"].eq("Negative profit"), "location"].astype(str)
    assert negative.str.contains("Los Angeles").any()
    west = build_regions(frame, date(2026, 1, 1), date(2026, 1, 31), country="US", region_token="US\x1fWest", level="city")
    assert set(west.loss_table["city"]) == {"Tiny", "Los Angeles"}
    east = build_regions(frame, date(2026, 1, 1), date(2026, 1, 31), country="US", region_token="US\x1fEast", level="city")
    assert east.loss_table.empty


@optional_cleaned_sample
def test_regional_page_empty_state_filters_and_exports() -> None:
    app = AppTest.from_file(str(APP), default_timeout=60)
    app.run()
    _section(app).set_value("Regions").run()
    assert not app.exception
    assert app.session_state["active_dataset"].row_count == 9994
    assert not any(button.label == "Open Data Upload" for button in app.button)

    _install(app, pd.DataFrame({"order_date": pd.to_datetime(["2026-01-01"]), "sales": [8.0]}))
    _section(app).set_value("Regions").run()
    assert not app.exception
    assert _visible(app, "country, region, state, or city")
    assert "Total Geographic Sales" not in {metric.label for metric in app.metric}

    frame = _shop()
    stored = frame.copy()
    _install(app, frame)
    _section(app).set_value("Regions").run()
    assert not app.exception
    metrics = {metric.label: str(metric.value) for metric in app.metric}
    assert metrics["Total Geographic Sales"] == "$220.00"
    assert metrics["Countries"] == "2"
    assert metrics["Sales with Missing Geographic Information"] == "$7.00"
    assert _visible(app, "not verified real-world locations")
    assert _visible(app, "including locations with fewer than 5 order lines")
    assert _visible(app, "Diagnostic comparisons use at least 5 order lines")
    next(box for box in app.selectbox if box.label == "Geographic level").set_value("City").run()
    assert not app.exception
    metrics = {metric.label: str(metric.value) for metric in app.metric}
    assert metrics["Sales with Missing Geographic Information"] == "$15.00"
    assert any("Portland" in element.value.to_string() for element in app.dataframe)
    next(box for box in app.selectbox if box.label == "Country").set_value("Canada").run()
    assert not app.exception
    metrics = {metric.label: str(metric.value) for metric in app.metric}
    assert metrics["Total Geographic Sales"] == "$45.00"
    labels = [button.label for button in app.download_button]
    assert "Download country performance" in labels
    assert "Download regional performance" in labels
    assert "Download state performance" in labels
    assert "Download city performance" in labels
    assert "Download selected geographic performance" in labels
    assert "Download loss-making locations" in labels
    assert "Download geographic contribution" in labels
    next(box for box in app.selectbox if box.label == "Country").set_value("All countries").run()
    assert not app.exception
    app.date_input[0].set_value((date(2026, 1, 1), date(2026, 1, 31))).run()
    assert not app.exception
    metrics = {metric.label: str(metric.value) for metric in app.metric}
    assert metrics["Total Geographic Sales"] == "$110.00"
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
