"""Tests for canonical geographic analytics."""

from __future__ import annotations

import pandas as pd
import pytest

from src.analytics.input import AnalyticsDataError
from src.analytics.regions import (
    bottom_locations,
    bottom_locations_by_profit,
    city_performance,
    country_performance,
    geographic_contribution,
    geographic_overview,
    loss_making_locations,
    regional_performance,
    state_performance,
    top_locations,
    top_locations_by_profit,
)


def _shop() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "order_id": ["O1", "O1", "O2", "O3", "O4", "O5", "O5", "O6"],
            "country": ["US", "US", "US", "Canada", "US", "US", "Canada", None],
            "region": ["West", "West", "East", "West", "West", "West", "West", None],
            "state": ["Oregon", "Oregon", "Maine", "Ontario", "Oregon", "Oregon", "Ontario", None],
            "city": ["Portland", "Portland", "Portland", "Toronto", None, "Portland", "Toronto", None],
            "sales": [100.0, 10.0, 30.0, 40.0, 8.0, 20.0, 5.0, 7.0],
            "profit": [50.0, 0.0, -10.0, 8.0, 2.0, 4.0, 1.0, 1.0],
            "quantity": [2, 1, 1, 1, 1, 1, 1, 1],
        }
    )


def test_overview_counts_recorded_places_and_reconciles_missing_sales() -> None:
    frame = _shop()
    before = frame.copy()
    overview = geographic_overview(frame)
    assert overview.sales_total == 220
    assert overview.profit_total == 56
    assert overview.profit_margin == pytest.approx(56 / 220)
    assert overview.line_count == 8
    assert overview.order_count == 6
    assert overview.country_count == 2
    assert overview.region_count == 2
    assert overview.state_count == 3
    assert overview.city_count == 2
    reconciliation = overview.reconciliation.set_index("level")
    assert reconciliation.loc["country", "missing_line_count"] == 1
    assert reconciliation.loc["country", "missing_sales"] == 7
    assert reconciliation.loc["country", "named_sales"] == 213
    assert reconciliation.loc["city", "missing_sales"] == 15
    assert reconciliation.loc["city", "named_sales"] == 205
    assert overview.note is not None
    assert "not a place" in overview.note
    pd.testing.assert_frame_equal(frame, before)


def test_country_and_region_keep_shared_names_separate() -> None:
    countries = country_performance(_shop())
    regions = regional_performance(_shop())
    assert countries.grouping == ("country",)
    assert regions.grouping == ("country", "region")
    assert regions.note is not None
    assert "two countries stays separate" in regions.note
    by_country = countries.table.set_index("country")
    assert by_country.loc["US", "sales"] == 168
    assert by_country.loc["US", "profit"] == 46
    assert int(by_country.loc["US", "order_count"]) == 3
    assert by_country.loc["US", "line_count"] == 5
    assert by_country.loc["Canada", "sales"] == 45
    assert int(by_country.loc["Canada", "order_count"]) == 1
    assert float(by_country.loc["US", "cumulative_sales_share"]) == pytest.approx(168 / 220)
    assert float(by_country.loc["Canada", "cumulative_sales_share"]) == pytest.approx(213 / 220)
    assert countries.unlabeled_line_count == 1
    assert countries.unlabeled_sales == 7
    assert countries.split_order_count == 1
    by_region = regions.table.set_index(["country", "region"])
    assert by_region.loc[("US", "West"), "sales"] == 138
    assert int(by_region.loc[("US", "West"), "order_count"]) == 2
    assert by_region.loc[("US", "East"), "sales"] == 30
    assert by_region.loc[("US", "East"), "profit"] == -10
    assert by_region.loc[("Canada", "West"), "sales"] == 45
    assert regions.unlabeled_sales == 7


def test_state_and_city_do_not_merge_the_same_name() -> None:
    states = state_performance(_shop())
    cities = city_performance(_shop())
    assert states.grouping == ("country", "region", "state")
    assert "not assumed to be a US state" in (states.note or "")
    assert cities.grouping == ("country", "region", "state", "city")
    by_state = states.table.set_index(["country", "state"])
    assert by_state.loc[("US", "Oregon"), "sales"] == 138
    assert int(by_state.loc[("US", "Oregon"), "order_count"]) == 2
    assert by_state.loc[("Canada", "Ontario"), "sales"] == 45
    by_city = cities.table.set_index(["state", "city"])
    portland_oregon = by_city.loc[("Oregon", "Portland")]
    assert portland_oregon["sales"] == 130
    assert portland_oregon["profit"] == 54
    assert float(portland_oregon["profit_margin"]) == pytest.approx(54 / 130)
    line_mean = ((50 / 100) + (0 / 10) + (4 / 20)) / 3
    assert float(portland_oregon["profit_margin"]) != pytest.approx(line_mean)
    assert portland_oregon["quantity"] == 4
    assert portland_oregon["line_count"] == 3
    assert int(portland_oregon["order_count"]) == 1
    assert by_city.loc[("Maine", "Portland"), "sales"] == 30
    assert by_city.loc[("Ontario", "Toronto"), "sales"] == 45
    assert cities.unlabeled_sales == 15
    assert cities.split_order_count == 1
    assert float(portland_oregon["sales_share"]) == pytest.approx(130 / 220)
    assert float(by_city.loc[("Ontario", "Toronto"), "cumulative_sales_share"]) == pytest.approx(175 / 220)


def test_rankings_loss_making_locations_and_contribution() -> None:
    frame = _shop()
    top = top_locations(frame, level="city", limit=1)
    assert top.loc[0, "city"] == "Portland"
    assert top.loc[0, "state"] == "Oregon"
    bottom = bottom_locations(frame, level="city", limit=1)
    assert bottom.loc[0, "state"] == "Maine"
    assert bottom.loc[0, "sales"] == 30
    assert top_locations_by_profit(frame, level="city", limit=1).loc[0, "state"] == "Oregon"
    assert bottom_locations_by_profit(frame, level="region", limit=1).loc[0, "region"] == "East"
    losses = loss_making_locations(frame, level="city")
    assert list(losses["state"]) == ["Maine"]
    assert losses.loc[0, "profit"] == -10
    contribution = geographic_contribution(frame, level="country")
    assert list(contribution.table["country"]) == ["US", "Canada"]
    with pytest.raises(AnalyticsDataError) as caught:
        top_locations(frame, level="city", limit=0)
    assert caught.value.code == "invalid_input"


def test_missing_higher_levels_change_the_grouping_and_are_explained() -> None:
    without_country = _shop().drop(columns=["country"])
    regions = regional_performance(without_country)
    assert regions.grouping == ("region",)
    assert "region alone" in (regions.note or "")
    assert regions.table.set_index("region").loc["West", "sales"] == 183
    cities = city_performance(without_country)
    assert cities.grouping == ("region", "state", "city")
    assert cities.table.set_index(["state", "city"]).loc[("Oregon", "Portland"), "sales"] == 130

    without_region = _shop().drop(columns=["region"])
    fallback = regional_performance(without_region)
    assert fallback.grouping == ("country",)
    assert "Region is unavailable" in (fallback.note or "")
    assert fallback.table.set_index("country").loc["US", "sales"] == 168

    only_city = pd.DataFrame({"city": ["Portland", "Portland", "Toronto"], "sales": [10.0, 5.0, 7.0]})
    combined = city_performance(only_city)
    assert combined.grouping == ("city",)
    assert "cannot be separated" in (combined.note or "")
    assert combined.table.set_index("city").loc["Portland", "sales"] == 15
    assert "order_count" not in combined.table.columns

    incomplete = pd.DataFrame(
        {
            "country": ["US"],
            "region": [None],
            "state": ["Washington"],
            "city": ["Seattle"],
            "sales": [12.0],
        }
    )
    row = city_performance(incomplete).table.iloc[0]
    assert row["city"] == "Seattle"
    assert pd.isna(row["region"])
    assert not bool(row["hierarchy_complete"])


def test_zero_sales_missing_profit_and_required_fields() -> None:
    zeros = pd.DataFrame(
        {
            "city": ["A", "B"],
            "state": ["One", "Two"],
            "sales": [0.0, 0.0],
            "profit": [1.0, -1.0],
        }
    )
    result = city_performance(zeros)
    assert result.note is not None
    assert "total sales are zero" in result.note
    assert "total profit is zero" in result.note
    assert result.table["sales_share"].isna().all()
    assert result.table["profit_share"].isna().all()

    bare = pd.DataFrame({"region": ["West", "West"], "sales": [3.0, 4.0]})
    assert "profit" not in regional_performance(bare).table.columns
    assert geographic_overview(bare).order_count is None
    with pytest.raises(AnalyticsDataError) as missing_profit:
        top_locations_by_profit(bare, level="region")
    assert missing_profit.value.code == "missing_field"
    with pytest.raises(AnalyticsDataError) as missing_state:
        state_performance(pd.DataFrame({"State": ["Oregon"], "Sales": [5.0]}))
    assert missing_state.value.code == "missing_field"
    with pytest.raises(AnalyticsDataError) as missing_region:
        regional_performance(pd.DataFrame({"city": ["Paris"], "sales": [5.0]}))
    assert missing_region.value.code == "missing_field"


def test_regional_calls_leave_the_input_unchanged() -> None:
    frame = _shop()
    before = frame.copy()
    geographic_overview(frame)
    country_performance(frame)
    regional_performance(frame)
    state_performance(frame)
    city_performance(frame)
    geographic_contribution(frame, level="state")
    top_locations(frame, level="city")
    bottom_locations(frame, level="city")
    top_locations_by_profit(frame, level="city")
    bottom_locations_by_profit(frame, level="region")
    loss_making_locations(frame, level="city")
    pd.testing.assert_frame_equal(frame, before)
