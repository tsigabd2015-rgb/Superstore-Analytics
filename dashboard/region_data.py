"""Regional analytics figures for one canonical order-line table.

The calculations come from the regional analytics engine. This module chooses
which of those results to show and does not replace their totals. It does not
import Streamlit or Plotly.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import pandas as pd

from dashboard.components.empty_selection import note_for_empty_selection
from dashboard.overview_data import ChartSeries, KpiValue, slice_by_order_date
from src.analytics.aggregates import PROFIT_MARGIN_DEFINITION, format_currency, missing_profit_notice, summarise_lines
from src.analytics.explanations import DEFAULT_THRESHOLDS, EMPTY_EXPLANATION, Explanation, explain_regions
from src.analytics.regions import (
    LocationGrouping,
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

DEFAULT_LIMIT = 10
_LEVEL_LABELS = {
    "country": "Country",
    "region": "Region",
    "state": "State/Administrative Area",
    "city": "City",
}
_PERFORMANCE = {
    "country": country_performance,
    "region": regional_performance,
    "state": state_performance,
    "city": city_performance,
}
_PROFIT_ABSENT = "Profit was not recorded. It is not calculated from cost."
_NAME_NOTE = "Distinct recorded names, not verified locations."
_CITY_COUNT_NOTE = (
    "Distinct city names. A city name that appears in two states counts once in this figure. "
    "City rankings use city and state, so those locations stay on separate rows."
)
_DASH = "—"


@dataclass(frozen=True)
class RegionModel:
    """KPIs, charts, tables, and CSV text for one filtered regional view."""

    kpis: tuple[KpiValue, ...]
    notes: tuple[str, ...]
    level: str
    performance_table: pd.DataFrame
    performance_note: str | None
    top_by_sales: ChartSeries | None
    bottom_by_sales: ChartSeries | None
    top_by_profit: ChartSeries | None
    bottom_by_profit: ChartSeries | None
    loss_chart: ChartSeries | None
    margin_chart: ChartSeries | None
    quantity_chart: ChartSeries | None
    sales_contribution: ChartSeries | None
    profit_contribution: ChartSeries | None
    cumulative: ChartSeries | None
    loss_table: pd.DataFrame
    reconciliation: pd.DataFrame
    country_csv: str | None
    region_csv: str | None
    state_csv: str | None
    city_csv: str | None
    selected_csv: str
    loss_csv: str | None
    contribution_csv: str
    insight: str | None = None
    explanation: Explanation = EMPTY_EXPLANATION
    diagnostic_table: pd.DataFrame | None = None
    diagnostic_highlights: tuple[str, ...] = ()
    diagnostic_note: str | None = None
    diagnostic_csv: str | None = None


def supported_levels(columns: object) -> tuple[tuple[str, str], ...]:
    """Return geographic levels whose columns are present, in hierarchy order."""
    names = set(columns)
    return tuple((name, _LEVEL_LABELS[name]) for name in _LEVEL_LABELS if name in names)


def country_filter_options(
    frame: pd.DataFrame,
    start: date | None,
    end: date | None,
) -> tuple[str, ...]:
    """Return recorded country names in the selected dates."""
    scoped = _scope(frame, start, end, None, None)
    if "country" not in scoped.columns:
        return ()
    return tuple(sorted(str(value) for value in scoped["country"].dropna().unique()))


def region_filter_options(
    frame: pd.DataFrame,
    start: date | None,
    end: date | None,
    country: str | None,
) -> tuple[tuple[str, str], ...]:
    """Return region choices as ``(label, token)`` pairs.

    When country is present, each token keeps the country with the region so
    the same region name in two countries stays separate.
    """
    scoped = _scope(frame, start, end, country, None)
    if "region" not in scoped.columns:
        return ()
    choices: list[tuple[str, str]] = []
    if "country" in scoped.columns:
        pairs = scoped.loc[scoped["region"].notna(), ["country", "region"]].drop_duplicates()
        for row in pairs.to_dict(orient="records"):
            country_part = "" if pd.isna(row["country"]) else str(row["country"])
            region_part = str(row["region"])
            label = f"{_DASH if country_part == '' else country_part} · {region_part}"
            choices.append((label, f"{country_part}\x1f{region_part}"))
    else:
        for value in scoped["region"].dropna().unique():
            text = str(value)
            choices.append((text, f"\x1f{text}"))
    return tuple(sorted(set(choices), key=lambda item: item[0]))


def region_cache_key(
    dataset_id: str,
    start: date | None,
    end: date | None,
    country: str | None,
    region_token: str | None,
    level: str,
    limit: int,
) -> str:
    """Return the cache key for one dataset, filter, level, and limit."""
    start_text = "all" if start is None else start.isoformat()
    end_text = "all" if end is None else end.isoformat()
    return (
        f"regions|{dataset_id}|{start_text}|{end_text}|{country or ''}|{region_token or ''}|"
        f"{level}|{limit}"
    )


def load_regions(
    cache: dict[str, object],
    dataset_id: str,
    frame: pd.DataFrame,
    start: date | None,
    end: date | None,
    country: str | None,
    region_token: str | None,
    level: str,
    limit: int,
) -> RegionModel:
    """Return a cached regional view, building it when the key is new."""
    key = region_cache_key(dataset_id, start, end, country, region_token, level, limit)
    found = cache.get(key)
    if isinstance(found, RegionModel):
        return found
    model = build_regions(frame, start, end, country, region_token, level, limit)
    cache[key] = model
    return model


def build_regions(
    frame: pd.DataFrame,
    start: date | None,
    end: date | None,
    country: str | None = None,
    region_token: str | None = None,
    level: str = "country",
    limit: int = DEFAULT_LIMIT,
) -> RegionModel:
    """Build the regional page for the selected filters.

    Args:
        frame: Canonical order lines. The object is not modified.
        start: First order date to include, or ``None`` when dates are not filtered.
        end: Last order date to include.
        country: One recorded country, or ``None`` for every country.
        region_token: One country-and-region token from :func:`region_filter_options`.
        level: ``country``, ``region``, ``state``, or ``city``.
        limit: Maximum locations in each ranking chart, from 1 to 50.

    Returns:
        KPI cards, charts, tables, and CSV text.
    """
    scoped = _scope(frame, start, end, country, region_token)
    columns = set(scoped.columns)
    chosen = level if level in columns else next(name for name, _label in supported_levels(columns))
    count = limit if isinstance(limit, int) and not isinstance(limit, bool) and 1 <= limit <= 50 else DEFAULT_LIMIT
    has_profit = "profit" in columns
    overview = geographic_overview(scoped)
    groupings = {
        "country": country_performance(scoped) if "country" in columns else None,
        "region": regional_performance(scoped) if "region" in columns else None,
        "state": state_performance(scoped) if "state" in columns else None,
        "city": city_performance(scoped) if "city" in columns else None,
    }
    selected = groupings[chosen] if groupings[chosen] is not None else _PERFORMANCE[chosen](scoped)
    contribution = geographic_contribution(scoped, level=chosen)
    top_sales = top_locations(scoped, level=chosen, limit=count)
    bottom_sales = bottom_locations(scoped, level=chosen, limit=count)
    top_profit = top_locations_by_profit(scoped, level=chosen, limit=count) if has_profit else None
    bottom_profit = bottom_locations_by_profit(scoped, level=chosen, limit=count) if has_profit else None
    losses = loss_making_locations(scoped, level=chosen) if has_profit else None
    shown = selected.table.head(count)
    return RegionModel(
        kpis=_kpis(overview, chosen, has_profit),
        notes=_notes(frame, scoped, start, end, country, region_token, overview.note, selected.note, has_profit),
        level=chosen,
        performance_table=selected.table,
        performance_note=selected.note,
        top_by_sales=_bar(top_sales, "sales", "Top locations by sales", "Sales", "#1F6FEB"),
        bottom_by_sales=_bar(bottom_sales, "sales", "Bottom locations by sales", "Sales", "#16345C"),
        top_by_profit=_bar(top_profit, "profit", "Top locations by profit", "Profit", "#16345C") if top_profit is not None else None,
        bottom_by_profit=_bar(bottom_profit, "profit", "Bottom locations by profit", "Profit", "#16345C") if bottom_profit is not None else None,
        loss_chart=_bar(None if losses is None else losses.head(count), "profit", "Loss-making locations", "Profit", "#16345C"),
        margin_chart=_column(shown, "profit_margin", "Profit margin by location", "Profit margin"),
        quantity_chart=_bar(shown, "quantity", "Quantity by location", "Quantity", "#1F6FEB"),
        sales_contribution=_column(shown, "sales_share", "Sales contribution", "Sales contribution"),
        profit_contribution=_column(shown, "profit_share", "Profit contribution", "Profit contribution"),
        cumulative=_cumulative(contribution.table),
        loss_table=losses if losses is not None else _empty(),
        reconciliation=_with_coverage(overview.reconciliation, overview.sales_total),
        country_csv=_csv(groupings["country"]),
        region_csv=_csv(groupings["region"]),
        state_csv=_csv(groupings["state"]),
        city_csv=_csv(groupings["city"]),
        selected_csv=selected.table.to_csv(index=False),
        loss_csv=None if losses is None else losses.to_csv(index=False),
        contribution_csv=contribution.table.to_csv(index=False),
        insight=_insight(selected.table, chosen),
        explanation=explain_regions(scoped, level=chosen),
        **_diagnostic_fields(groupings, overview.profit_margin, has_profit),
    )


def _scope(
    frame: pd.DataFrame,
    start: date | None,
    end: date | None,
    country: str | None,
    region_token: str | None,
) -> pd.DataFrame:
    scoped = slice_by_order_date(frame, start, end) if start is not None and end is not None else frame.copy()
    if country and "country" in scoped.columns:
        scoped = scoped.loc[scoped["country"].eq(country)].copy()
    if region_token and "region" in scoped.columns:
        country_part, region_part = region_token.split("\x1f", 1)
        scoped = scoped.loc[scoped["region"].eq(region_part)]
        if "country" in scoped.columns:
            if country_part == "":
                scoped = scoped.loc[scoped["country"].isna()]
            else:
                scoped = scoped.loc[scoped["country"].eq(country_part)]
        scoped = scoped.copy()
    return scoped


def _kpis(overview: object, level: str, has_profit: bool) -> tuple[KpiValue, ...]:
    sales = _money("Total Geographic Sales", overview.sales_total, "Sales on every line in the selected filters.")
    if has_profit:
        profit = _money("Total Geographic Profit", overview.profit_total, None)
        margin = (
            KpiValue(
                "Overall Profit Margin",
                "Unavailable",
                False,
                overview.margin_note or "Profit margin is undefined because sales are zero or were not recorded.",
            )
            if overview.profit_margin is None
            else KpiValue("Overall Profit Margin", f"{overview.profit_margin:.1%}", True, PROFIT_MARGIN_DEFINITION)
        )
    else:
        profit = KpiValue("Total Geographic Profit", "Unavailable", False, _PROFIT_ABSENT)
        margin = KpiValue("Overall Profit Margin", "Unavailable", False, _PROFIT_ABSENT)
    return (
        sales,
        profit,
        margin,
        _count("Countries", overview.country_count, "Country is not in this dataset."),
        _count("Regions", overview.region_count, "Region is not in this dataset."),
        _count("States/Administrative Areas", overview.state_count, "State is not in this dataset."),
        _count("Cities", overview.city_count, "City is not in this dataset.", note=_CITY_COUNT_NOTE),
        _missing(overview, level),
    )


def _missing(overview: object, level: str) -> KpiValue:
    table = overview.reconciliation
    label = "Sales with Missing Geographic Information"
    note = (
        f"Sales on lines with no recorded {level}. "
        "Those lines stay in the totals and are not given a place name."
    )
    if table.empty or level not in set(table["level"].astype(str)):
        return KpiValue(label, "Unavailable", False, note)
    row = table.loc[table["level"].astype(str).eq(level)].iloc[0]
    if int(row["missing_line_count"]) == 0:
        return KpiValue(label, "$0.00", True, f"Every line in the selected filters has a recorded {level}.")
    return _money(label, row["missing_sales"], note)


def _count(label: str, value: int | None, absent: str, note: str = _NAME_NOTE) -> KpiValue:
    if value is None:
        return KpiValue(label, "Unavailable", False, absent)
    return KpiValue(label, f"{value:,}", True, note)


def _insight(table: pd.DataFrame, level: str) -> str | None:
    if table.empty or "sales" not in table.columns:
        return None
    records = [
        row
        for row in table.to_dict(orient="records")
        if row.get("sales") is not None and not pd.isna(row.get("sales"))
    ]
    if not records:
        return None
    lead = sorted(records, key=lambda row: (-float(row["sales"]), _location_label(row)))[0]
    sentence = f"{_location_label(lead)} has the highest {level} sales at {format_currency(float(lead['sales']))}."
    if level == "city":
        sentence += " City rankings are one row per city and state. The Cities count is distinct city names."
    return sentence


def _money(label: str, value: object, note: str | None) -> KpiValue:
    if value is None or pd.isna(value):
        return KpiValue(label, "Unavailable", False, note or "This sales total was not recorded.")
    return KpiValue(label, format_currency(float(value)), True, note)


def _notes(
    frame: pd.DataFrame,
    scoped: pd.DataFrame,
    start: date | None,
    end: date | None,
    country: str | None,
    region_token: str | None,
    overview_note: str | None,
    performance_note: str | None,
    has_profit: bool,
) -> tuple[str, ...]:
    notes = [
        "The Cities count is the number of distinct city names. "
        "City performance, rankings, and loss-making locations are one row per city and state. "
        "The same city name in two states counts once in the Cities figure and stays on separate rows. "
        "Country, region, and state counts are distinct recorded names. "
        "These counts are not verified real-world locations.",
        "Place names are shown in charts and tables. Coordinates are not available, so a map is not drawn.",
        "Geographic coverage is named sales divided by total sales. It uses recorded names, not coordinates or postal addresses.",
    ]
    if start is not None and end is not None:
        notes.append(f"Order dates {start.strftime('%d %b %Y')} to {end.strftime('%d %b %Y')}.")
        if "order_date" in frame.columns:
            undated = int(frame["order_date"].isna().sum())
            if undated:
                notes.append(f"{undated} lines have no order date and are outside the date range.")
    if country:
        notes.append(f"Country: {country}.")
    if region_token:
        notes.append(_region_note(region_token, "country" in frame.columns))
    empty_note = note_for_empty_selection(frame, scoped, start, end)
    if empty_note:
        notes.append(empty_note)
    coverage = summarise_lines(scoped)
    notice = missing_profit_notice(
        coverage.profit_missing_count,
        coverage.profit_recorded_count,
        coverage.line_count,
    )
    if notice:
        notes.append(notice)
    if overview_note:
        notes.append(overview_note)
    if performance_note:
        notes.append(performance_note)
    if has_profit:
        notes.append(
            "Profit share is location profit divided by total profit. "
            "A share can be negative, or above 100%, when locations offset each other."
        )
    return tuple(dict.fromkeys(notes))


def _region_note(token: str, has_country: bool) -> str:
    country_part, region_part = token.split("\x1f", 1)
    if not has_country:
        return f"Region: {region_part}."
    if country_part == "":
        return f"Region: {region_part}, on lines with no recorded country."
    return f"Region: {country_part} · {region_part}."


def _bar(
    table: pd.DataFrame | None,
    measure: str,
    title: str,
    y_title: str,
    color: str,
) -> ChartSeries | None:
    plotted = _points(table, measure)
    if plotted is None:
        return None
    labels, values = plotted
    return ChartSeries(
        title=title,
        kind="bar",
        x=tuple(reversed(labels)),
        y=tuple(reversed(values)),
        x_title="Location",
        y_title=y_title,
        color=color,
        hover=tuple("" for _ in labels),
        note="A dash means that geographic value was not recorded. It is not a place name.",
        y_format="currency" if measure in {"sales", "profit"} else "number",
    )


def _column(table: pd.DataFrame | None, measure: str, title: str, y_title: str) -> ChartSeries | None:
    plotted = _points(table, measure)
    if plotted is None:
        return None
    labels, values = plotted
    percent = measure in {"profit_margin", "sales_share", "profit_share"}
    return ChartSeries(
        title=title,
        kind="column",
        x=tuple(labels),
        y=tuple(values),
        x_title="Location",
        y_title=y_title,
        color="#1F6FEB",
        hover=tuple("" for _ in labels),
        note=(
            f"{PROFIT_MARGIN_DEFINITION} A dash means that geographic value was not recorded. It is not a place name."
            if measure == "profit_margin"
            else "Profit contribution is location profit divided by selected profit. It is shown only when selected profit is positive."
            if measure == "profit_share"
            else "A dash means that geographic value was not recorded. It is not a place name."
        ),
        y_format="percent" if percent else "number",
    )


def _cumulative(table: pd.DataFrame) -> ChartSeries | None:
    if table.empty or "cumulative_sales_share" not in table.columns:
        return None
    labels: list[str] = []
    values: list[float] = []
    hover: list[str] = []
    for position, row in enumerate(table.to_dict(orient="records"), start=1):
        cumulative = row.get("cumulative_sales_share")
        if cumulative is None or pd.isna(cumulative):
            continue
        labels.append(str(position))
        values.append(float(cumulative))
        hover.append(_location_label(row))
    if not labels:
        return None
    return ChartSeries(
        title="Cumulative sales contribution",
        kind="line",
        x=tuple(labels),
        y=tuple(values),
        x_title="Sales rank",
        y_title="Cumulative sales contribution",
        color="#1F6FEB",
        hover=tuple(hover),
        note="This line is cumulative sales contribution in sales-rank order. It is not profit contribution.",
        y_format="percent",
    )


def _points(table: pd.DataFrame | None, measure: str) -> tuple[list[str], list[float]] | None:
    if table is None or table.empty or measure not in table.columns:
        return None
    labels: list[str] = []
    values: list[float] = []
    for row in table.to_dict(orient="records"):
        value = row.get(measure)
        if value is None or pd.isna(value):
            continue
        labels.append(_location_label(row))
        values.append(float(value))
    if not labels:
        return None
    return labels, values


def _location_label(row: dict[str, object]) -> str:
    parts: list[str] = []
    for key in ("country", "region", "state", "city"):
        if key not in row:
            continue
        value = row[key]
        parts.append(_DASH if value is None or pd.isna(value) else str(value))
    return " · ".join(parts)


def _with_coverage(table: pd.DataFrame, sales_total: float | None) -> pd.DataFrame:
    rows = table.copy()
    if rows.empty:
        return rows
    coverage: list[object] = []
    for named in rows["named_sales"]:
        if named is None or pd.isna(named) or sales_total is None or sales_total == 0:
            coverage.append(pd.NA)
        else:
            coverage.append(float(named) / float(sales_total))
    rows["coverage"] = pd.Series(coverage, index=rows.index, dtype="Float64")
    return rows


def _csv(grouping: LocationGrouping | None) -> str | None:
    if grouping is None:
        return None
    return grouping.table.to_csv(index=False)


def _diagnostic_fields(
    groupings: dict[str, LocationGrouping | None],
    selection_margin: float | None,
    has_profit: bool,
) -> dict[str, object]:
    columns = ["level", "location", "role", "sales", "profit", "profit_margin", "sales_share", "order_count", "line_count"]
    if not has_profit:
        return {
            "diagnostic_table": pd.DataFrame(columns=columns),
            "diagnostic_highlights": (),
            "diagnostic_note": "Profit was not recorded, so margin and loss are omitted. Profit is not calculated from cost.",
            "diagnostic_csv": None,
        }
    minimum = DEFAULT_THRESHOLDS.min_group_lines
    rows: list[dict[str, object]] = []
    highlights: list[str] = []
    omitted = 0
    for level in ("region", "state", "city"):
        grouping = groupings.get(level)
        if grouping is None or grouping.table.empty:
            continue
        labeled = _diagnostic_rows(grouping)
        eligible = [row for row in labeled if int(row["line_count"]) >= minimum]
        omitted += sum(1 for row in labeled if 0 < int(row["line_count"]) < minimum)
        if len(eligible) < 2:
            highlights.append(
                f"{level.capitalize()}: fewer than two locations have at least {minimum} lines, "
                "so underperforming and stronger locations are not compared."
            )
            continue
        negatives = [row for row in eligible if _diagnostic_number(row.get("profit")) is not None and _diagnostic_number(row["profit"]) < 0]
        weak = []
        if selection_margin is not None:
            for row in eligible:
                margin = _diagnostic_number(row.get("profit_margin"))
                sales = _diagnostic_number(row.get("sales"))
                share = _diagnostic_number(row.get("sales_share"))
                profit = _diagnostic_number(row.get("profit"))
                if margin is None or sales in (None, 0) or share is None or (profit is not None and profit < 0):
                    continue
                if share >= DEFAULT_THRESHOLDS.material_sales_share and selection_margin - margin >= DEFAULT_THRESHOLDS.margin_gap:
                    weak.append(row)
        flagged = {str(row["location"]) for row in negatives + weak}
        stronger = [
            row
            for row in eligible
            if row["location"] not in flagged
            and _diagnostic_number(row.get("profit_margin")) is not None
            and _diagnostic_number(row.get("sales")) not in (None, 0)
        ]
        comparison = max(stronger, key=lambda row: (_diagnostic_number(row["profit_margin"]) or 0, str(row["location"]))) if stronger and flagged else None
        for row in negatives:
            rows.append({**row, "role": "Negative profit"})
        for row in weak:
            rows.append({**row, "role": "Weak margin"})
        if comparison is not None:
            rows.append({**comparison, "role": "Stronger comparison"})
        if negatives:
            names = ", ".join(str(row["location"]) for row in negatives[:3])
            highlights.append(
                f"{level.capitalize()}: {len(negatives)} location{'s' if len(negatives) != 1 else ''} "
                f"with at least {minimum} lines {'have' if len(negatives) != 1 else 'has'} negative recorded profit. "
                f"Examples: {names}. Negative profit is a total below zero. It is not a weak positive margin."
            )
        if weak:
            chosen = min(weak, key=lambda row: (_diagnostic_number(row["profit_margin"]) or 0, str(row["location"])))
            highlights.append(
                f"{level.capitalize()}: {chosen['location']} accounts for {_diagnostic_number(chosen['sales_share']):.1%} of selected sales "
                f"with a recorded margin of {_diagnostic_number(chosen['profit_margin']):.1%}"
                + (f", compared with {selection_margin:.1%} for the selection." if selection_margin is not None else ".")
                + " This describes the selected lines. It does not identify a cause."
            )
        if comparison is not None:
            highlights.append(
                f"{level.capitalize()}: {comparison['location']} is a stronger comparison, "
                f"with a recorded margin of {_diagnostic_number(comparison['profit_margin']):.1%}."
            )
    note = (
        f"A location is listed only when it has at least {minimum} order lines. "
        f"A weak margin also needs at least {DEFAULT_THRESHOLDS.material_sales_share:.0%} of selected sales "
        f"and a margin at least {DEFAULT_THRESHOLDS.margin_gap:.0%} below the selection. "
        f"{PROFIT_MARGIN_DEFINITION} Margin is omitted when sales are zero. Missing profit is not treated as zero. "
        "These figures describe the selected lines. They do not identify a cause."
    )
    if omitted:
        note += f" {omitted} location{'s' if omitted != 1 else ''} {'were' if omitted != 1 else 'was'} left out for having fewer than {minimum} lines."
    table = pd.DataFrame(rows, columns=columns) if rows else pd.DataFrame(columns=columns)
    return {
        "diagnostic_table": table,
        "diagnostic_highlights": tuple(highlights),
        "diagnostic_note": note,
        "diagnostic_csv": table.to_csv(index=False),
    }


def _diagnostic_rows(grouping: LocationGrouping) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    keys = grouping.grouping
    level = keys[-1] if keys else ""
    for record in grouping.table.to_dict(orient="records"):
        parts: list[str] = []
        missing = False
        for key in keys:
            value = record.get(key)
            if value is None or pd.isna(value):
                missing = True
                break
            parts.append(str(value))
        if missing or not parts:
            continue
        sales = record.get("sales")
        profit = record.get("profit")
        margin = record.get("profit_margin")
        share = record.get("sales_share")
        orders = record.get("order_count")
        rows.append(
            {
                "level": level,
                "location": " · ".join(parts),
                "sales": None if sales is None or pd.isna(sales) else float(sales),
                "profit": None if profit is None or pd.isna(profit) else float(profit),
                "profit_margin": None if margin is None or pd.isna(margin) else float(margin),
                "sales_share": None if share is None or pd.isna(share) else float(share),
                "order_count": None if orders is None or pd.isna(orders) else int(orders),
                "line_count": int(record.get("line_count") or 0),
            }
        )
    return rows


def _diagnostic_number(value: object) -> float | None:
    if value is None or pd.isna(value):
        return None
    return float(value)


def _empty() -> pd.DataFrame:
    return pd.DataFrame()
