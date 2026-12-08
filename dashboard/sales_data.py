"""Sales analytics figures for one canonical order-line table.

The calculations come from the sales analytics engine. This module chooses
which of those results to show and does not replace their totals. It does not
import Streamlit or Plotly.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import pandas as pd

from dashboard.design import ACCENT, NAVY
from dashboard.overview_data import ChartSeries, KpiValue, _calendar_status, slice_by_order_date
from src.analytics.aggregates import (
    AVERAGE_ORDER_VALUE_DEFINITION,
    PROFIT_MARGIN_DEFINITION,
    aggregate_by_order_date,
    format_currency,
    profit_margin,
    summarise_lines,
)
from src.analytics.sales import (
    SalesExtremes,
    SalesOverview,
    daily_sales,
    extreme_sales_periods,
    month_over_month_growth,
    monthly_sales,
    quarter_over_quarter_growth,
    quarterly_sales,
    sales_by_calendar_month,
    sales_by_calendar_quarter,
    sales_overview,
    year_over_year_growth,
    yearly_sales,
)

TREND_CHOICES: tuple[tuple[str, str], ...] = (
    ("Daily", "day"),
    ("Monthly", "month"),
    ("Quarterly", "quarter"),
    ("Yearly", "year"),
)
GROWTH_CHOICES: tuple[tuple[str, str], ...] = (
    ("Month-over-month", "month"),
    ("Quarter-over-quarter", "quarter"),
    ("Year-over-year", "year"),
)
DEFAULT_TREND = "month"
DEFAULT_GROWTH = "month"

_ORDERS_ABSENT = "Unique orders need order_id. Order lines were not counted as orders."
_TREND_TITLES = {
    "day": "Daily sales",
    "month": "Monthly sales",
    "quarter": "Quarterly sales",
    "year": "Yearly sales",
}
_GROWTH_TITLES = {
    "month": "Month-over-month growth",
    "quarter": "Quarter-over-quarter growth",
    "year": "Year-over-year growth",
}
_TREND_LOADERS = {
    "day": daily_sales,
    "month": monthly_sales,
    "quarter": quarterly_sales,
    "year": yearly_sales,
}
_GROWTH_LOADERS = {
    "month": month_over_month_growth,
    "quarter": quarter_over_quarter_growth,
    "year": year_over_year_growth,
}


@dataclass(frozen=True)
class GrowthPoint:
    """One chronological period and its growth against the previous period."""

    period: str
    growth: float | None
    absolute_change: float | None
    note: str | None
    incomplete: bool | None


@dataclass(frozen=True)
class PeriodExtreme:
    """A highest or lowest period. Hidden when the comparison is too thin."""

    label: str
    period: str | None
    sales: str | None
    visible: bool


@dataclass(frozen=True)
class SalesModel:
    """KPIs, charts, and CSV text for one dataset and date range."""

    kpis: tuple[KpiValue, ...]
    trend: ChartSeries | None
    growth: ChartSeries | None
    growth_points: tuple[GrowthPoint, ...]
    calendar_month: ChartSeries | None
    calendar_quarter: ChartSeries | None
    extremes: tuple[PeriodExtreme, ...]
    extreme_note: str | None
    notes: tuple[str, ...]
    summary_csv: str
    period_csv: str
    insight: str | None = None
    profit_trend: ChartSeries | None = None


def sales_cache_key(
    dataset_id: str,
    start: date,
    end: date,
    period: str,
    growth: str,
) -> str:
    """Return the cache key for one dataset, date range, and grain."""
    return f"sales|{dataset_id}|{start.isoformat()}|{end.isoformat()}|{period}|{growth}"


def load_sales(
    cache: dict[str, object],
    dataset_id: str,
    frame: pd.DataFrame,
    start: date,
    end: date,
    period: str,
    growth: str,
) -> SalesModel:
    """Return a cached sales view, building it when the key is new.

    The cache stores plain results, not widgets or charts. A different dataset
    id, date range, trend grain, or growth grain is a different entry.
    """
    key = sales_cache_key(dataset_id, start, end, period, growth)
    found = cache.get(key)
    if isinstance(found, SalesModel):
        return found
    model = build_sales(frame, start, end, period, growth)
    cache[key] = model
    return model


def build_sales(
    frame: pd.DataFrame,
    start: date,
    end: date,
    period: str = DEFAULT_TREND,
    growth: str = DEFAULT_GROWTH,
) -> SalesModel:
    """Build the sales page for the selected order dates.

    Args:
        frame: Canonical order lines. The object is not modified.
        start: First order date to include.
        end: Last order date to include.
        period: ``day``, ``month``, ``quarter``, or ``year``.
        growth: ``month``, ``quarter``, or ``year``.

    Returns:
        KPI cards, the selected trend, growth, seasonality, extremes, and CSV text.
    """
    if period not in _TREND_LOADERS:
        period = DEFAULT_TREND
    if growth not in _GROWTH_LOADERS:
        growth = DEFAULT_GROWTH
    scoped = slice_by_order_date(frame, start, end)
    overview = sales_overview(scoped)
    totals = summarise_lines(scoped)
    periods = _TREND_LOADERS[period](scoped)
    growth_table = _GROWTH_LOADERS[growth](scoped)
    points = tuple(_growth_point(row) for row in growth_table.itertuples(index=False))
    extremes = extreme_sales_periods(scoped)
    yearly = yearly_sales(scoped)
    months = sales_by_calendar_month(scoped)
    kpis = _kpis(overview, totals)
    trend = _trend(periods, period)
    return SalesModel(
        kpis=kpis,
        trend=trend,
        growth=_growth_chart(points, growth),
        growth_points=points,
        calendar_month=_season_chart(
            sales_by_calendar_month(scoped),
            label_column="month_name",
            average_column="average_monthly_sales",
            title="Average sales by calendar month",
            axis="Calendar month",
            note=(
                "Each bar pools that calendar month across the years in the selected dates. "
                "This is seasonality, not the chronological monthly trend. "
                "The height is the average of those yearly monthly totals."
            ),
        ),
        calendar_quarter=_season_chart(
            sales_by_calendar_quarter(scoped),
            label_column="quarter_name",
            average_column="average_quarterly_sales",
            title="Average sales by calendar quarter",
            axis="Calendar quarter",
            note=(
                "Each bar pools that calendar quarter across the years in the selected dates. "
                "This is seasonality, not the chronological quarterly trend. "
                "The height is the average of those yearly quarterly totals."
            ),
        ),
        extremes=_extremes(extremes),
        extreme_note=extremes.note,
        notes=tuple(_range_notes(frame, scoped, start, end)),
        summary_csv=_summary_csv(kpis),
        period_csv=_period_csv(periods),
        insight=_insight(extremes, points, months, yearly, growth),
        profit_trend=_profit_trend(scoped, period, trend),
    )


def _kpis(overview: SalesOverview, totals: object) -> tuple[KpiValue, ...]:
    sales = _money_kpi(
        "Total Sales",
        overview.sales_total,
        absent_note="No order lines fall in the selected dates.",
    )
    profit_total = getattr(totals, "profit_total")
    profit = _money_kpi(
        "Total Profit",
        profit_total,
        absent_note="Profit was not recorded. It is not calculated from cost.",
    )
    margin_value, margin_note = profit_margin(profit_total, overview.sales_total)
    margin = (
        KpiValue("Profit Margin", "Unavailable", False, margin_note)
        if margin_value is None
        else KpiValue("Profit Margin", f"{margin_value:.1%}", True, PROFIT_MARGIN_DEFINITION)
    )
    if overview.order_count is None:
        orders = KpiValue("Unique Orders", "Unavailable", False, _ORDERS_ABSENT)
        average = KpiValue("Average Order Value", "Unavailable", False, _ORDERS_ABSENT)
    elif overview.order_count == 0 or overview.average_order_value is None:
        orders = KpiValue("Unique Orders", "0", True, "No order id was recorded in this date range.")
        average = KpiValue(
            "Average Order Value",
            "Unavailable",
            False,
            "Average order value needs at least one order with an order id.",
        )
    else:
        orders = KpiValue("Unique Orders", f"{overview.order_count:,}", True, None)
        average = KpiValue(
            "Average Order Value",
            _money(overview.average_order_value),
            True,
            AVERAGE_ORDER_VALUE_DEFINITION,
        )
    daily = _money_kpi(
        "Average Daily Sales",
        overview.average_daily_sales,
        absent_note="Average daily sales needs at least one dated line with sales.",
    )
    lines = KpiValue("Total Order Lines", f"{overview.line_count:,}", True, None)
    dates = KpiValue("Distinct transaction dates", f"{overview.distinct_date_count:,}", True, None)
    return (sales, profit, margin, orders, average, daily, lines, dates)


def _money_kpi(label: str, value: float | None, *, absent_note: str) -> KpiValue:
    if value is None:
        return KpiValue(label, "Unavailable", False, absent_note)
    return KpiValue(label, _money(value), True, None)


def _trend(periods: pd.DataFrame, period: str) -> ChartSeries | None:
    dated = periods.loc[periods["period"].ne("Undated")]
    labels: list[str] = []
    values: list[float] = []
    hover: list[str] = []
    incomplete = False
    for row in dated.itertuples(index=False):
        if pd.isna(row.sales):
            continue
        labels.append(str(row.period))
        values.append(float(row.sales))
        flag = _flag(row.incomplete)
        if flag:
            incomplete = True
        hover.append(_period_hover(row.order_count, row.line_count, flag, period))
    if not labels:
        return None
    note = "Only periods with recorded order dates are shown. Missing periods are not added."
    if incomplete and period == "year":
        note += " A partial calendar year does not cover 1 January through 31 December. Orders in all 12 months do not make a year complete."
    elif incomplete:
        note += " An incomplete period does not cover its full calendar span."
    return ChartSeries(
        title=_TREND_TITLES[period],
        kind="line",
        x=tuple(labels),
        y=tuple(values),
        x_title="Order period",
        y_title="Sales",
        color=ACCENT,
        hover=tuple(hover),
        note=note,
        y_format="currency",
    )


def _growth_point(row: object) -> GrowthPoint:
    sales = getattr(row, "sales")
    previous = getattr(row, "previous_sales")
    change = None
    if not pd.isna(sales) and not pd.isna(previous):
        change = float(sales) - float(previous)
    growth = getattr(row, "growth")
    note = getattr(row, "growth_note")
    return GrowthPoint(
        period=str(getattr(row, "period")),
        growth=None if pd.isna(growth) else float(growth),
        absolute_change=change,
        note=None if note is None or pd.isna(note) else str(note),
        incomplete=_flag(getattr(row, "incomplete")),
    )


def _growth_chart(points: tuple[GrowthPoint, ...], growth: str) -> ChartSeries | None:
    labels: list[str] = []
    values: list[float] = []
    hover: list[str] = []
    omitted = 0
    for point in points:
        if point.growth is None:
            omitted += 1
            continue
        labels.append(point.period)
        values.append(point.growth)
        change = "unavailable" if point.absolute_change is None else _money(point.absolute_change)
        status = _calendar_status(growth, point.incomplete)
        hover.append(f"Sales change: {change} | {status}")
    if not labels:
        return None
    note = (
        "The line is percentage growth against the previous calendar period, not the sales total. "
        "The hover shows the sales change, which is current sales minus previous sales. "
        "Missing previous periods and previous sales of zero are omitted."
    )
    if omitted:
        note += f" {omitted} period{'s' if omitted != 1 else ''} omitted."
    return ChartSeries(
        title=_GROWTH_TITLES[growth],
        kind="line",
        x=tuple(labels),
        y=tuple(values),
        x_title="Order period",
        y_title="Growth",
        color="#16345C",
        hover=tuple(hover),
        note=note,
        y_format="percent",
    )


def _season_chart(
    table: pd.DataFrame,
    *,
    label_column: str,
    average_column: str,
    title: str,
    axis: str,
    note: str,
) -> ChartSeries | None:
    if table.empty or label_column not in table.columns:
        return None
    labels: list[str] = []
    values: list[float] = []
    hover: list[str] = []
    for row in table.itertuples(index=False):
        average = getattr(row, average_column)
        if pd.isna(average):
            continue
        labels.append(str(getattr(row, label_column)))
        values.append(float(average))
        total = getattr(row, "sales")
        total_text = "unavailable" if pd.isna(total) else _money(float(total))
        hover.append(
            f"Total sales: {total_text} | Years: {int(getattr(row, 'year_count')):,} | "
            f"Lines: {int(getattr(row, 'line_count')):,}"
        )
    if not labels:
        return None
    return ChartSeries(
        title=title,
        kind="column",
        x=tuple(labels),
        y=tuple(values),
        x_title=axis,
        y_title="Average sales",
        color=ACCENT,
        hover=tuple(hover),
        note=note,
        y_format="currency",
    )


def _extremes(result: SalesExtremes) -> tuple[PeriodExtreme, ...]:
    note = result.note
    return (
        _extreme("Highest-sales month", result.highest_month, result.highest_month_sales, note, "month"),
        _extreme("Lowest-sales month", result.lowest_month, result.lowest_month_sales, note, "month"),
        _extreme("Highest-sales year", result.highest_year, result.highest_year_sales, note, "year"),
        _extreme("Lowest-sales year", result.lowest_year, result.lowest_year_sales, note, "year"),
    )


def _extreme(
    label: str,
    period: str | None,
    sales: float | None,
    note: str | None,
    grain: str,
) -> PeriodExtreme:
    thin = note is not None and f"Only one {grain} has recorded sales." in note
    missing = note is not None and f"No {grain} has recorded sales." in note
    visible = period is not None and sales is not None and not thin and not missing
    return PeriodExtreme(
        label=label,
        period=period,
        sales=None if sales is None else _money(sales),
        visible=visible,
    )


def _period_hover(order_count: object, line_count: object, incomplete: bool | None, period: str) -> str:
    if order_count is None or pd.isna(order_count):
        orders = "Orders: unavailable"
    else:
        orders = f"Orders: {int(order_count):,}"
    status = _calendar_status(period, incomplete)
    return f"{orders} | Lines: {int(line_count):,} | {status}"


def _summary_csv(kpis: tuple[KpiValue, ...]) -> str:
    table = pd.DataFrame(
        {"measure": [item.label for item in kpis], "value": [item.value for item in kpis]}
    )
    return table.to_csv(index=False)


def _period_csv(periods: pd.DataFrame) -> str:
    dated = periods.loc[periods["period"].ne("Undated"), ["period", "sales", "line_count", "order_count", "incomplete"]]
    exported = dated.copy()
    exported["order_count"] = exported["order_count"].astype("Int64")
    return exported.to_csv(index=False)


def _range_notes(frame: pd.DataFrame, scoped: pd.DataFrame, start: date, end: date) -> list[str]:
    notes = [f"Selected order dates: {start:%d %b %Y} to {end:%d %b %Y}."]
    if "order_date" in frame.columns:
        missing = int(frame["order_date"].isna().sum())
        if missing == 1:
            notes.append("1 line has no order date and is outside this range.")
        elif missing:
            notes.append(f"{missing:,} lines have no order date and are outside this range.")
    if scoped.empty:
        notes.append("No order lines fall in the selected dates.")
    return notes


def _flag(value: object) -> bool | None:
    if value is None or pd.isna(value):
        return None
    return bool(value)


def _profit_trend(frame: pd.DataFrame, period: str, sales_trend: ChartSeries | None) -> ChartSeries | None:
    if sales_trend is None or "profit" not in frame.columns:
        return None
    summary = aggregate_by_order_date(frame, period=period)
    by_period = {str(row.period): row.profit for row in summary.itertuples(index=False)}
    labels: list[str] = []
    values: list[float] = []
    hover: list[str] = []
    for label, status in zip(sales_trend.x, sales_trend.hover, strict=True):
        profit = by_period.get(label)
        if profit is None or pd.isna(profit):
            continue
        labels.append(label)
        values.append(float(profit))
        hover.append(status)
    if not labels:
        return None
    return ChartSeries(
        title="Profit trend",
        kind="line",
        x=tuple(labels),
        y=tuple(values),
        x_title="Order period",
        y_title="Profit",
        color=NAVY,
        hover=tuple(hover),
        note="Profit is the sum of recorded line profit in each order period, using the same periods as the sales trend.",
        y_format="currency",
    )


def _insight(
    extremes: SalesExtremes,
    points: tuple[GrowthPoint, ...],
    months: pd.DataFrame,
    yearly: pd.DataFrame,
    growth: str,
) -> str | None:
    sentences: list[str] = []
    if extremes.highest_month and extremes.lowest_month and extremes.highest_month != extremes.lowest_month:
        sentences.append(
            f"{extremes.highest_month} has the highest monthly sales"
            + (f" at {_money(extremes.highest_month_sales)}" if extremes.highest_month_sales is not None else "")
            + f", and {extremes.lowest_month} has the lowest"
            + (f" at {_money(extremes.lowest_month_sales)}" if extremes.lowest_month_sales is not None else "")
            + "."
        )
    elif not months.empty and "average_monthly_sales" in months.columns:
        ranked = months.loc[months["average_monthly_sales"].notna()]
        if not ranked.empty:
            best = ranked.sort_values("average_monthly_sales", ascending=False, kind="mergesort").iloc[0]
            sentences.append(
                f"{best['month_name']} has the highest average monthly sales at {_money(float(best['average_monthly_sales']))}."
            )
    observed = [point for point in points if point.growth is not None]
    if observed:
        latest = observed[-1]
        sentences.append(
            f"The latest {growth} comparison, {latest.period}, changed by {latest.growth:.1%} against the previous period."
        )
    if not yearly.empty and "incomplete" in yearly.columns and bool(yearly["incomplete"].fillna(False).any()):
        sentences.append(
            "A partial calendar year does not cover 1 January through 31 December, so year comparisons use the recorded days only."
        )
    if not sentences:
        return None
    return " ".join(sentences)


def _money(value: float) -> str:
    return format_currency(value)
