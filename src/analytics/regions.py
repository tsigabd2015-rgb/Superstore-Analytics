"""Geographic analytics for any canonical order-line table.

One row is one order line. Locations are grouped by the geographic fields
that are present. Country is included with region, and country, region, and
state are included with city, so the same name in two places stays on two
rows. A missing name is not replaced with a place. Those lines stay in the
reconciliation totals.

An order is counted in a location only when every line that has a name at
that level shares the location. An order split across locations is not
assigned to one of them. Sales remain on the line where they were recorded.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from src.analytics.aggregates import profit_margin, summarise_lines
from src.analytics.input import AnalyticsDataError, validate_analytics_frame

_LEVELS = ("country", "region", "state", "city")
_HIGHER = {
    "country": (),
    "region": ("country",),
    "state": ("country", "region"),
    "city": ("country", "region", "state"),
}


@dataclass(frozen=True)
class GeographicOverview:
    """Dataset totals and the geographic names that are actually recorded."""

    sales_total: float | None
    profit_total: float | None
    profit_margin: float | None
    line_count: int
    order_count: int | None
    country_count: int | None
    region_count: int | None
    state_count: int | None
    city_count: int | None
    reconciliation: pd.DataFrame
    note: str | None


@dataclass(frozen=True)
class LocationGrouping:
    """Totals for one geographic grouping, with unlabeled sales kept aside."""

    table: pd.DataFrame
    grouping: tuple[str, ...]
    note: str | None
    unlabeled_line_count: int
    unlabeled_sales: float | None
    unlabeled_profit: float | None
    split_order_count: int


def geographic_overview(frame: pd.DataFrame) -> GeographicOverview:
    """Return dataset sales and the number of recorded geographic names.

    Missing country, region, state, and city values are not counted as
    places. Their sales are reported in the reconciliation table. Distinct
    counts are names in each column. The same city name in two states counts
    once here and twice in the city table.

    Args:
        frame: Canonical order lines. The object is not modified.

    Returns:
        Headline totals and a reconciliation row for each geographic column.

    Raises:
        AnalyticsDataError: ``sales`` is missing or a present canonical column
            has the wrong type.
    """
    checked = _require_sales(frame)
    totals = summarise_lines(checked)
    present = [level for level in _LEVELS if level in checked.columns]
    notes = [
        "Distinct counts use recorded names. A missing geographic value is not a place.",
        "City, state, and region performance tables keep the same name in different higher-level places on separate rows.",
    ]
    if not present:
        notes.append("No country, region, state, or city column is present.")
    if totals.sales_total == 0:
        notes.append("Sales contribution is undefined because total sales are zero.")
    if "profit" in checked.columns and totals.profit_total == 0:
        notes.append("Profit contribution is undefined because total profit is zero.")
    return GeographicOverview(
        sales_total=totals.sales_total,
        profit_total=totals.profit_total,
        profit_margin=totals.profit_margin,
        line_count=totals.line_count,
        order_count=totals.order_count,
        country_count=_distinct(checked, "country"),
        region_count=_distinct(checked, "region"),
        state_count=_distinct(checked, "state"),
        city_count=_distinct(checked, "city"),
        reconciliation=_reconciliation(checked, present),
        note=" ".join(notes),
    )


def country_performance(frame: pd.DataFrame) -> LocationGrouping:
    """Return sales and orders for each recorded country.

    Args:
        frame: Canonical order lines. The object is not modified.

    Returns:
        One row per country. Lines with no country stay in the reconciliation.

    Raises:
        AnalyticsDataError: ``country`` or ``sales`` is missing.
    """
    return _performance(frame, level="country")


def regional_performance(frame: pd.DataFrame) -> LocationGrouping:
    """Return sales and orders by region, with country when that column exists.

    When region is absent and country exists, the result is the country
    grouping and the note says region is unavailable.

    Args:
        frame: Canonical order lines. The object is not modified.

    Returns:
        One row per region, or per country when region is unavailable.

    Raises:
        AnalyticsDataError: Neither ``country`` nor ``region`` is present.
    """
    return _performance(frame, level="region")


def state_performance(frame: pd.DataFrame) -> LocationGrouping:
    """Return sales and orders by administrative area.

    ``state`` is not assumed to be a US state. Country and region are part of
    the grouping when those columns exist, so the same area name in two
    countries stays separate.

    Args:
        frame: Canonical order lines. The object is not modified.

    Returns:
        One row per state within the available higher-level geography.

    Raises:
        AnalyticsDataError: ``state`` or ``sales`` is missing.
    """
    return _performance(frame, level="state")


def city_performance(frame: pd.DataFrame) -> LocationGrouping:
    """Return sales and orders by city within the available higher-level places.

    Args:
        frame: Canonical order lines. The object is not modified.

    Returns:
        One row per city. The same city name under a different state, region,
        or country stays on its own row when that column exists.

    Raises:
        AnalyticsDataError: ``city`` or ``sales`` is missing.
    """
    return _performance(frame, level="city")


def geographic_contribution(frame: pd.DataFrame, *, level: str) -> LocationGrouping:
    """Return location sales and profit shares of the whole dataset.

    Args:
        frame: Canonical order lines. The object is not modified.
        level: ``country``, ``region``, ``state``, or ``city``.

    Returns:
        The location table sorted by sales, with cumulative sales contribution.
    """
    return _performance(frame, level=level)


def top_locations(frame: pd.DataFrame, *, level: str, limit: int = 10) -> pd.DataFrame:
    """Return the highest-sales locations.

    Args:
        frame: Canonical order lines. The object is not modified.
        level: ``country``, ``region``, ``state``, or ``city``.
        limit: Maximum number of rows. Ties are broken by the geographic keys.

    Returns:
        Up to ``limit`` locations in sales-rank order.
    """
    count = _positive_limit(limit)
    return _performance(frame, level=level).table.head(count).reset_index(drop=True)


def bottom_locations(frame: pd.DataFrame, *, level: str, limit: int = 10) -> pd.DataFrame:
    """Return the lowest-sales locations.

    Args:
        frame: Canonical order lines. The object is not modified.
        level: ``country``, ``region``, ``state``, or ``city``.
        limit: Maximum number of rows.

    Returns:
        Up to ``limit`` locations with recorded sales, lowest sales first.
    """
    count = _positive_limit(limit)
    table = _performance(frame, level=level).table
    ranked = table.loc[table["sales"].notna()].sort_values(
        ["sales", *_grouping_columns(table)],
        ascending=[True, *_ascending(table)],
        na_position="last",
        kind="mergesort",
    )
    return ranked.head(count).reset_index(drop=True)


def top_locations_by_profit(frame: pd.DataFrame, *, level: str, limit: int = 10) -> pd.DataFrame:
    """Return the highest-profit locations.

    Args:
        frame: Canonical order lines. The object is not modified.
        level: ``country``, ``region``, ``state``, or ``city``.
        limit: Maximum number of rows.

    Returns:
        Up to ``limit`` locations with recorded profit, highest profit first.

    Raises:
        AnalyticsDataError: The profit column is absent.
    """
    return _profit_extreme(frame, level=level, limit=limit, highest=True)


def bottom_locations_by_profit(frame: pd.DataFrame, *, level: str, limit: int = 10) -> pd.DataFrame:
    """Return the lowest-profit locations.

    Args:
        frame: Canonical order lines. The object is not modified.
        level: ``country``, ``region``, ``state``, or ``city``.
        limit: Maximum number of rows.

    Returns:
        Up to ``limit`` locations with recorded profit, lowest profit first.

    Raises:
        AnalyticsDataError: The profit column is absent.
    """
    return _profit_extreme(frame, level=level, limit=limit, highest=False)


def loss_making_locations(frame: pd.DataFrame, *, level: str, limit: int | None = None) -> pd.DataFrame:
    """Return locations whose total profit is below zero.

    Args:
        frame: Canonical order lines. The object is not modified.
        level: ``country``, ``region``, ``state``, or ``city``.
        limit: Maximum number of rows. All loss-making locations are returned
            when ``limit`` is omitted.

    Returns:
        Locations with negative profit, lowest profit first.

    Raises:
        AnalyticsDataError: The profit column is absent.
    """
    checked = _require_profit(frame)
    table = _performance(checked, level=level).table
    losses = table.loc[table["profit"].notna() & table["profit"].lt(0)].sort_values(
        ["profit", *_grouping_columns(table)],
        ascending=[True, *_ascending(table)],
        na_position="last",
        kind="mergesort",
    )
    if limit is not None:
        losses = losses.head(_positive_limit(limit))
    return losses.reset_index(drop=True)


def _performance(frame: pd.DataFrame, *, level: str) -> LocationGrouping:
    checked = _require_sales(frame)
    keys, grain, note = _grouping(checked, level)
    named = checked.loc[checked[grain].notna()].copy()
    unlabeled = checked.loc[checked[grain].isna()].copy()
    table, split_count = _aggregate(named, keys, checked)
    table = _add_contribution(table, keys, checked)
    notes = [note, _missing_note(grain, len(unlabeled))]
    if split_count == 1:
        notes.append(
            "1 order has lines in more than one location and is not counted in a location's order total. "
            "Its sales remain on each line's location."
        )
    elif split_count > 1:
        notes.append(
            f"{split_count} orders have lines in more than one location and are not counted in a location's order total. "
            "Their sales remain on each line's location."
        )
    totals = summarise_lines(checked)
    if totals.sales_total == 0:
        notes.append("Sales contribution is undefined because total sales are zero.")
    if "profit" in checked.columns and totals.profit_total == 0:
        notes.append("Profit contribution is undefined because total profit is zero.")
    return LocationGrouping(
        table=table,
        grouping=keys,
        note=" ".join(part for part in notes if part),
        unlabeled_line_count=len(unlabeled),
        unlabeled_sales=_observed_sum(unlabeled, "sales"),
        unlabeled_profit=_observed_sum(unlabeled, "profit") if "profit" in checked.columns else None,
        split_order_count=split_count,
    )


def _grouping(frame: pd.DataFrame, level: str) -> tuple[tuple[str, ...], str, str]:
    if level not in _LEVELS:
        raise AnalyticsDataError(
            "Geographic levels are country, region, state, or city.",
            code="invalid_input",
        )
    if level == "region":
        if "region" in frame.columns and "country" in frame.columns:
            return (
                ("country", "region"),
                "region",
                "Regions are grouped by country and region. The same region name in two countries stays separate.",
            )
        if "region" in frame.columns:
            return (
                ("region",),
                "region",
                "Country is unavailable. Regions are grouped by region alone, so the same region name in different countries cannot be separated.",
            )
        if "country" in frame.columns:
            return (
                ("country",),
                "country",
                "Region is unavailable. Results are grouped by country.",
            )
        raise AnalyticsDataError(
            "Regional analysis needs country or region.",
            code="missing_field",
        )
    if level not in frame.columns:
        raise AnalyticsDataError(
            f"{level.capitalize()} analysis needs {level} and sales.",
            code="missing_field",
        )
    keys = tuple(name for name in (*_HIGHER[level], level) if name in frame.columns)
    return keys, level, _level_note(level, keys)


def _level_note(level: str, keys: tuple[str, ...]) -> str:
    if level == "country":
        return "Countries are grouped by country."
    if level == "state":
        higher = [name for name in keys if name != "state"]
        if higher:
            joined = " and ".join(higher)
            return (
                f"States are grouped by state together with {joined}. "
                "State is an administrative area and is not assumed to be a US state."
            )
        return "States are grouped by state. State is an administrative area and is not assumed to be a US state."
    higher = [name for name in keys if name != "city"]
    if higher:
        joined = ", ".join(higher)
        return (
            f"Cities are grouped by {joined}, and city. "
            "The same city name under different higher-level values stays on separate rows."
        )
    return (
        "Higher-level geography is unavailable. Cities are grouped by city alone, "
        "so identical city names in different places cannot be separated."
    )


def _missing_note(grain: str, missing_count: int) -> str:
    if missing_count == 0:
        return ""
    if missing_count == 1:
        return f"1 line has no {grain} and is excluded from the location list. It is not given a {grain} name."
    return (
        f"{missing_count} lines have no {grain} and are excluded from the location list. "
        f"They are not given a {grain} name."
    )


def _aggregate(
    named: pd.DataFrame,
    keys: tuple[str, ...],
    available: pd.DataFrame,
) -> tuple[pd.DataFrame, int]:
    columns = _measure_columns(keys, available)
    if named.empty:
        return pd.DataFrame(columns=columns), 0
    grouped = named.groupby(list(keys), dropna=False, sort=False)
    table = grouped.size().rename("line_count").to_frame()
    table["sales"] = grouped["sales"].sum(min_count=1)
    if "profit" in available.columns:
        table["profit"] = grouped["profit"].sum(min_count=1)
        table["profit_margin"] = _margins(table["sales"], table["profit"])
    if "quantity" in available.columns:
        table["quantity"] = grouped["quantity"].sum(min_count=1)
    table["hierarchy_complete"] = _hierarchy_complete(table.reset_index(), keys).to_numpy()
    table = table.reset_index()
    split_count = 0
    if "order_id" in available.columns:
        counts, split_count = _order_counts(named, keys)
        table["order_count"] = [_count_for(row, keys, counts) for row in table.to_dict(orient="records")]
    return table.loc[:, [name for name in columns if name in table.columns]], split_count


def _order_counts(named: pd.DataFrame, keys: tuple[str, ...]) -> tuple[dict[tuple[str | None, ...], int], int]:
    located = named.loc[named["order_id"].notna(), ["order_id", *keys]].copy()
    if located.empty:
        return {}, 0
    located["_signature"] = _signatures(located, keys)
    distinct = located.groupby("order_id", sort=False)["_signature"].nunique(dropna=False)
    split = distinct.loc[distinct.gt(1)]
    stable_ids = distinct.loc[distinct.eq(1)].index
    stable = located.loc[located["order_id"].isin(stable_ids)]
    assigned = stable.groupby("order_id", sort=False)["_signature"].first()
    counts = assigned.value_counts().to_dict()
    return counts, int(len(split))


def _add_contribution(table: pd.DataFrame, keys: tuple[str, ...], population: pd.DataFrame) -> pd.DataFrame:
    totals = summarise_lines(population)
    if table.empty:
        ordered = table.copy()
        ordered["sales_share"] = pd.Series(dtype="Float64")
        ordered["sales_rank"] = pd.Series(dtype="Float64")
        ordered["cumulative_sales_share"] = pd.Series(dtype="Float64")
    else:
        ordered = table.sort_values(
            ["sales", *keys],
            ascending=[False, *([True] * len(keys))],
            na_position="last",
            kind="mergesort",
        ).reset_index(drop=True)
        ordered["sales_share"] = [_share(value, totals.sales_total) for value in ordered["sales"]]
        ordered["sales_rank"] = ordered["sales"].rank(method="min", ascending=False)
        ordered["cumulative_sales_share"] = pd.Series(ordered["sales_share"], dtype="Float64").cumsum()
    if "profit" in ordered.columns:
        if ordered.empty:
            ordered["profit_share"] = pd.Series(dtype="Float64")
            ordered["profit_rank"] = pd.Series(dtype="Float64")
        else:
            ordered["profit_share"] = [_share(value, totals.profit_total) for value in ordered["profit"]]
            ordered["profit_rank"] = ordered["profit"].rank(method="min", ascending=False)
    return ordered.loc[:, _display_columns(ordered, keys)].reset_index(drop=True)


def _reconciliation(frame: pd.DataFrame, levels: list[str]) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for level in levels:
        missing = frame.loc[frame[level].isna()]
        named = frame.loc[frame[level].notna()]
        rows.append(
            {
                "level": level,
                "named_count": int(frame[level].nunique(dropna=True)),
                "missing_line_count": len(missing),
                "missing_sales": _observed_sum(missing, "sales"),
                "named_sales": _observed_sum(named, "sales"),
            }
        )
    return pd.DataFrame(rows)


def _hierarchy_complete(table: pd.DataFrame, keys: tuple[str, ...]) -> pd.Series:
    if table.empty:
        return pd.Series(dtype=bool)
    return table.loc[:, list(keys)].notna().all(axis=1)


def _measure_columns(keys: tuple[str, ...], available: pd.DataFrame) -> list[str]:
    columns = [*keys, "hierarchy_complete", "sales"]
    if "profit" in available.columns:
        columns.extend(["profit", "profit_margin"])
    if "quantity" in available.columns:
        columns.append("quantity")
    columns.append("line_count")
    if "order_id" in available.columns:
        columns.append("order_count")
    return columns


def _display_columns(table: pd.DataFrame, keys: tuple[str, ...]) -> list[str]:
    preferred = [
        *keys,
        "hierarchy_complete",
        "sales",
        "profit",
        "profit_margin",
        "quantity",
        "line_count",
        "order_count",
        "sales_share",
        "sales_rank",
        "cumulative_sales_share",
        "profit_share",
        "profit_rank",
    ]
    return [name for name in preferred if name in table.columns]


def _profit_extreme(frame: pd.DataFrame, *, level: str, limit: int, highest: bool) -> pd.DataFrame:
    count = _positive_limit(limit)
    checked = _require_profit(frame)
    table = _performance(checked, level=level).table
    ranked = table.loc[table["profit"].notna()].sort_values(
        ["profit", *_grouping_columns(table)],
        ascending=[not highest, *_ascending(table)],
        na_position="last",
        kind="mergesort",
    )
    return ranked.head(count).reset_index(drop=True)


def _grouping_columns(table: pd.DataFrame) -> list[str]:
    return [name for name in _LEVELS if name in table.columns]


def _ascending(table: pd.DataFrame) -> list[bool]:
    return [True for _name in _grouping_columns(table)]


def _signatures(frame: pd.DataFrame, keys: tuple[str, ...]) -> pd.Series:
    tokens = [frame[key].map(_token) for key in keys]
    return pd.Series(list(zip(*tokens, strict=True)), index=frame.index)


def _count_for(row: dict[str, object], keys: tuple[str, ...], counts: dict[tuple[str | None, ...], int]) -> int:
    signature = tuple(_token(row[key]) for key in keys)
    return int(counts.get(signature, 0))


def _token(value: object) -> str | None:
    if value is None or pd.isna(value):
        return None
    return str(value)


def _distinct(frame: pd.DataFrame, column: str) -> int | None:
    if column not in frame.columns:
        return None
    return int(frame[column].nunique(dropna=True))


def _require_profit(frame: pd.DataFrame) -> pd.DataFrame:
    checked = _require_sales(frame)
    if "profit" not in checked.columns:
        raise AnalyticsDataError(
            "Profit rankings need a profit column. Profit was not calculated from other fields.",
            code="missing_field",
        )
    return checked


def _require_sales(frame: pd.DataFrame) -> pd.DataFrame:
    checked = validate_analytics_frame(frame)
    if "sales" not in checked.columns:
        raise AnalyticsDataError("Geographic analysis needs sales.", code="missing_field")
    return checked


def _positive_limit(limit: int) -> int:
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise AnalyticsDataError("The location limit must be a positive integer.", code="invalid_input")
    return limit


def _margins(sales: pd.Series, profit: pd.Series) -> pd.Series:
    values: list[object] = []
    for sale, gain in zip(sales, profit, strict=True):
        sale_value = None if pd.isna(sale) else float(sale)
        gain_value = None if pd.isna(gain) else float(gain)
        margin, _note = profit_margin(gain_value, sale_value)
        values.append(pd.NA if margin is None else margin)
    return pd.Series(values, index=sales.index, dtype="Float64")


def _share(value: object, total: float | None) -> object:
    if value is None or pd.isna(value) or total is None or total == 0:
        return pd.NA
    return float(value) / float(total)


def _observed_sum(frame: pd.DataFrame, column: str) -> float | None:
    if frame.empty or column not in frame.columns or not frame[column].notna().any():
        return None
    return float(frame[column].sum(min_count=1))
