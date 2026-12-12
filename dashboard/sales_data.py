"""Sales analytics figures for one canonical order-line table.

The calculations come from the sales analytics engine. This module chooses
which of those results to show and does not replace their totals. It does not
import Streamlit or Plotly.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import pandas as pd

from dashboard.components.empty_selection import DATE_EMPTY_NOTE
from dashboard.design import ACCENT, NAVY
from dashboard.overview_data import ChartSeries, KpiValue, _calendar_status, slice_by_order_date
from src.analytics.aggregates import (
    AVERAGE_ORDER_VALUE_DEFINITION,
    PROFIT_MARGIN_DEFINITION,
    aggregate_by_order_date,
    format_currency,
    missing_profit_notice,
    paired_profit_margin,
    summarise_lines,
)
from src.analytics.explanations import EMPTY_EXPLANATION, Explanation, explain_sales
from src.analytics.input import AnalyticsDataError
from src.analytics.products import category_performance
from src.analytics.regions import regional_performance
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
    sales_by_segment,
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
MISSING_GROUP_LABEL = "Unlabelled (missing)"
PAIRED_MARGIN_EXPLANATION = (
    "Profit margin is calculated using only lines with both recorded profit and recorded sales. "
    "Lines missing either value remain included in sales totals but are excluded from the margin calculation."
)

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
class ComparisonView:
    """One historical comparison of regions, categories, or customer segments."""

    title: str
    note: str | None
    highlights: tuple[str, ...]
    sales_chart: ChartSeries | None
    share_chart: ChartSeries | None
    margin_chart: ChartSeries | None
    extra_chart: ChartSeries | None
    display_table: pd.DataFrame
    csv_label: str
    csv_name: str
    csv_text: str
    empty_message: str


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
    explanation: Explanation = EMPTY_EXPLANATION
    comparisons: tuple[ComparisonView, ...] = ()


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
        explanation=explain_sales(scoped, period=growth),
        comparisons=_comparisons(scoped),
    )


def _kpis(overview: SalesOverview, totals: object) -> tuple[KpiValue, ...]:
    sales = _money_kpi(
        "Total Sales",
        overview.sales_total,
        absent_note=DATE_EMPTY_NOTE,
    )
    profit_total = getattr(totals, "profit_total")
    if getattr(totals, "profit_missing_count", None) is None:
        profit_note = "Profit was not recorded. It is not calculated from cost."
    elif getattr(totals, "line_count", 0) == 0:
        profit_note = DATE_EMPTY_NOTE
    else:
        profit_note = "No recorded profit matches the selected filters."
    profit = _money_kpi("Total Profit", profit_total, absent_note=profit_note)
    margin_value, margin_note = totals.profit_margin, totals.margin_note
    margin = (
        KpiValue("Profit Margin", "Unavailable", False, margin_note)
        if margin_value is None
        else KpiValue("Profit Margin", f"{margin_value:.1%}", True, PROFIT_MARGIN_DEFINITION)
    )
    if overview.order_count is None:
        orders = KpiValue("Unique Orders", "Unavailable", False, _ORDERS_ABSENT)
        average = KpiValue("Average Order Value", "Unavailable", False, _ORDERS_ABSENT)
    elif getattr(totals, "line_count", None) == 0:
        orders = KpiValue("Unique Orders", "Unavailable", False, DATE_EMPTY_NOTE)
        average = KpiValue("Average Order Value", "Unavailable", False, DATE_EMPTY_NOTE)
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
        notes.append(DATE_EMPTY_NOTE)
    coverage = summarise_lines(scoped)
    notice = missing_profit_notice(
        coverage.profit_missing_count,
        coverage.profit_recorded_count,
        coverage.line_count,
    )
    if notice:
        notes.append(notice)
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


def _comparisons(frame: pd.DataFrame) -> tuple[ComparisonView, ...]:
    views: list[ComparisonView] = []
    region = _comparison(
        frame,
        regional_performance,
        title="Sales by region",
        noun="region",
        csv_label="Download regional sales",
        csv_name="sales_by_region.csv",
        empty_message="No recorded region is in the selected dates.",
        axis="Region",
    )
    if region is not None:
        views.append(region)
    category = _comparison(
        frame,
        category_performance,
        title="Sales by category",
        noun="category",
        csv_label="Download category sales",
        csv_name="sales_by_category.csv",
        empty_message="No recorded category is in the selected dates.",
        axis="Category",
    )
    if category is not None:
        views.append(category)
    segment = _comparison(
        frame,
        sales_by_segment,
        title="Sales by customer segment",
        noun="segment",
        csv_label="Download segment sales",
        csv_name="sales_by_segment.csv",
        empty_message="No recorded customer segment is in the selected dates.",
        axis="Customer segment",
        include_orders=True,
    )
    if segment is not None:
        views.append(segment)
    return tuple(views)


def _comparison(
    frame: pd.DataFrame,
    loader: object,
    *,
    title: str,
    noun: str,
    csv_label: str,
    csv_name: str,
    empty_message: str,
    axis: str,
    include_orders: bool = False,
) -> ComparisonView | None:
    try:
        result = loader(frame)  # type: ignore[operator]
    except AnalyticsDataError:
        return None
    keys = tuple(getattr(result, "grouping", ()) or ())
    if title == "Sales by region" and keys == ("country",):
        title = "Sales by country"
        noun = "country"
        axis = "Country"
        empty_message = "No recorded country is in the selected dates."
    grain = keys[-1] if keys else ""
    recorded = _recorded_group_names(frame, grain)
    missing_label = _missing_group_label(recorded)
    labeled = _labeled_rows(getattr(result, "table", pd.DataFrame()), keys, missing_label)
    labeled = _include_unlabelled_lines(frame, labeled, keys, missing_label)
    note = getattr(result, "note", None)
    reconciliation = _missing_sales_note(frame, labeled, noun, missing_label)
    if reconciliation:
        note = reconciliation if note is None else f"{note} {reconciliation}"
    return ComparisonView(
        title=title,
        note=None if note is None else str(note),
        highlights=_highlights(labeled, noun, include_orders=include_orders),
        sales_chart=_group_sales_chart(labeled, axis, noun),
        share_chart=_measure_chart(
            labeled,
            "sales_share",
            f"{axis} contribution to sales",
            "Share of sales",
            axis,
            "Each bar is that group's recorded sales divided by selected sales. The share is omitted when selected sales are zero.",
        ),
        margin_chart=_measure_chart(
            labeled,
            "profit_margin",
            f"{axis} profit margin",
            "Profit margin",
            axis,
            f"{PAIRED_MARGIN_EXPLANATION} A group is omitted when its sales are zero or profit was not recorded.",
        ),
        extra_chart=(
            _measure_chart(
                labeled,
                "average_order_value",
                "Average order value by segment",
                "Average order value",
                axis,
                "Average order value is segment sales divided by the distinct orders counted in that segment. It is omitted when no order id is recorded.",
                y_format="currency",
            )
            if include_orders
            else None
        ),
        display_table=_display_table(labeled, include_orders=include_orders),
        csv_label=csv_label,
        csv_name=csv_name,
        csv_text=_comparison_csv(labeled, include_orders=include_orders),
        empty_message=empty_message,
    )


def _missing_group_label(recorded: set[str]) -> str:
    """Return the display name for a missing group without merging a real name."""
    if MISSING_GROUP_LABEL not in recorded:
        return MISSING_GROUP_LABEL
    return "Unlabelled (missing) — not a recorded name"


def _recorded_group_names(frame: pd.DataFrame, grain: str) -> set[str]:
    if not grain or grain not in frame.columns:
        return set()
    return {str(value) for value in frame[grain].dropna().unique()}


def _labeled_rows(table: pd.DataFrame, keys: tuple[str, ...], missing_label: str) -> pd.DataFrame:
    if table.empty or not keys:
        return pd.DataFrame()
    rows: list[dict[str, object]] = []
    for record in table.to_dict(orient="records"):
        parts: list[str] = []
        for key in keys:
            value = record.get(key)
            parts.append(missing_label if value is None or pd.isna(value) else str(value))
        if not parts:
            continue
        record["label"] = missing_label if all(part == missing_label for part in parts) else " · ".join(parts)
        rows.append(record)
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows)


def _include_unlabelled_lines(
    frame: pd.DataFrame,
    labeled: pd.DataFrame,
    keys: tuple[str, ...],
    missing_label: str,
) -> pd.DataFrame:
    """Add one display row for lines the engine left out of the grouping table.

    The source frame is not changed. A group the table already labels is not added again.
    """
    grain = keys[-1] if keys else ""
    if not grain or grain not in frame.columns:
        return labeled
    omitted = frame.loc[frame[grain].isna()]
    if omitted.empty:
        return labeled
    if not labeled.empty and missing_label in set(labeled["label"].astype(str)):
        return labeled
    sales = _observed_amount(omitted, "sales")
    profit = _observed_amount(omitted, "profit")
    margin = None
    if "profit" in omitted.columns and "sales" in omitted.columns:
        margin, _margin_note = paired_profit_margin(omitted)
    totals = summarise_lines(frame)
    share = None
    if sales is not None and totals.sales_total not in (None, 0):
        share = float(sales) / float(totals.sales_total)
    orders = int(omitted["order_id"].nunique(dropna=True)) if "order_id" in omitted.columns else None
    average = float(sales) / orders if sales is not None and orders else None
    row: dict[str, object] = {key: pd.NA for key in keys}
    row.update(
        {
            "label": missing_label,
            "sales": sales,
            "profit": profit,
            "profit_margin": margin,
            "sales_share": share,
            "line_count": len(omitted),
            "order_count": orders,
            "average_order_value": average,
        }
    )
    addition = pd.DataFrame([row])
    if labeled.empty:
        return addition
    return pd.concat([labeled, addition], ignore_index=True)


def _observed_amount(frame: pd.DataFrame, column: str) -> float | None:
    if column not in frame.columns or not frame[column].notna().any():
        return None
    return float(frame[column].sum(min_count=1))


def _missing_sales_note(frame: pd.DataFrame, labeled: pd.DataFrame, noun: str, missing_label: str) -> str | None:
    if labeled.empty or "label" not in labeled.columns or "sales" not in labeled.columns:
        return None
    missing = labeled.loc[labeled["label"].astype(str).eq(missing_label)]
    sentences: list[str] = []
    if not missing.empty:
        amount = _observed_amount(missing, "sales")
        if amount is None:
            sentences.append(
                f"Lines with no recorded {noun} are shown as {missing_label}. "
                "Those lines remain included in the headline totals."
            )
        else:
            sentences.append(
                f"{_money(amount)} of selected sales has no recorded {noun} and is shown as {missing_label}. "
                "Those lines remain included in the headline totals."
            )
    grouped = _observed_amount(labeled, "sales")
    selected = summarise_lines(frame).sales_total
    if grouped is not None and selected is not None and abs(float(selected) - float(grouped)) > 0.005:
        sentences.append(
            f"This breakdown accounts for {_money(float(grouped))} of {_money(float(selected))} selected sales. "
            "The remainder stays in the headline totals."
        )
    if not sentences:
        return None
    return " ".join(sentences)


def _group_sales_chart(table: pd.DataFrame, axis: str, noun: str) -> ChartSeries | None:
    if table.empty or "sales" not in table.columns:
        return None
    plotted = table.loc[table["sales"].notna()].sort_values(["sales", "label"], kind="mergesort")
    if plotted.empty:
        return None
    plotted = plotted.iloc[::-1]
    labels = tuple(str(value) for value in plotted["label"])
    sales = tuple(float(value) for value in plotted["sales"])
    hover = tuple(_comparison_hover(row, noun) for row in plotted.itertuples(index=False))
    profit: tuple[float, ...] = ()
    if "profit" in plotted.columns and plotted["profit"].notna().all():
        profit = tuple(float(value) for value in plotted["profit"])
    return ChartSeries(
        title=f"Sales{' and profit' if profit else ''} by {noun}",
        kind="bar",
        x=labels,
        y=sales,
        x_title=axis,
        y_title="Sales",
        color=ACCENT,
        hover=hover,
        note=(
            "Sales are the sum of recorded line sales. Profit, when shown, is the sum of recorded line profit. "
            "Profit is not calculated from cost."
        ),
        y_format="currency",
        y_secondary=profit,
        secondary_name="Profit",
    )


def _measure_chart(
    table: pd.DataFrame,
    measure: str,
    title: str,
    y_title: str,
    axis: str,
    note: str,
    *,
    y_format: str = "percent",
) -> ChartSeries | None:
    if table.empty or measure not in table.columns:
        return None
    plotted = table.loc[table[measure].notna()]
    if plotted.empty:
        return None
    return ChartSeries(
        title=title,
        kind="column",
        x=tuple(str(value) for value in plotted["label"]),
        y=tuple(float(value) for value in plotted[measure]),
        x_title=axis,
        y_title=y_title,
        color=NAVY,
        hover=tuple(_comparison_hover(row, axis.lower()) for row in plotted.itertuples(index=False)),
        note=note,
        y_format=y_format,
    )


def _comparison_hover(row: object, noun: str) -> str:
    parts = [f"{noun}: {getattr(row, 'label')}"]
    sales = getattr(row, "sales", None)
    if sales is not None and not pd.isna(sales):
        parts.append(f"Sales: {_money(float(sales))}")
    share = getattr(row, "sales_share", None)
    if share is not None and not pd.isna(share):
        parts.append(f"Share of sales: {float(share):.1%}")
    profit = getattr(row, "profit", None)
    if profit is not None and not pd.isna(profit):
        parts.append(f"Profit: {_money(float(profit))}")
    margin = getattr(row, "profit_margin", None)
    if margin is not None and not pd.isna(margin):
        parts.append(f"Margin: {float(margin):.1%}")
    orders = getattr(row, "order_count", None)
    if orders is not None and not pd.isna(orders):
        parts.append(f"Orders: {int(orders):,}")
    average = getattr(row, "average_order_value", None)
    if average is not None and not pd.isna(average):
        parts.append(f"Average order value: {_money(float(average))}")
    return " | ".join(parts)


def _highlights(table: pd.DataFrame, noun: str, *, include_orders: bool) -> tuple[str, ...]:
    if table.empty or "sales" not in table.columns:
        return ()
    ranked = [row for row in table.itertuples(index=False) if not pd.isna(getattr(row, "sales"))]
    if not ranked:
        return ()
    lines: list[str] = []
    if len(ranked) == 1:
        only = ranked[0]
        lines.append(
            f"{only.label} is the only recorded {noun} in this selection, so strongest and weakest are not compared."
        )
    else:
        highest = max(ranked, key=lambda row: (float(row.sales), str(row.label)))
        lowest = min(ranked, key=lambda row: (float(row.sales), str(row.label)))
        lines.append(
            f"{highest.label} has the highest {noun} sales at {_money(float(highest.sales))}"
            f"{_share_phrase(highest)}. {lowest.label} has the lowest at {_money(float(lowest.sales))}"
            f"{_share_phrase(lowest)}."
        )
    margins = [
        row
        for row in ranked
        if getattr(row, "profit_margin", None) is not None and not pd.isna(getattr(row, "profit_margin"))
    ]
    if len(margins) >= 2:
        strongest = max(margins, key=lambda row: (float(row.profit_margin), str(row.label)))
        weakest = min(margins, key=lambda row: (float(row.profit_margin), str(row.label)))
        if strongest.label != weakest.label:
            lines.append(
                f"{strongest.label} has the highest recorded {noun} margin at {float(strongest.profit_margin):.1%}. "
                f"{weakest.label} has the lowest at {float(weakest.profit_margin):.1%}. "
                + PAIRED_MARGIN_EXPLANATION
            )
    if include_orders:
        averages = [
            row
            for row in ranked
            if getattr(row, "average_order_value", None) is not None and not pd.isna(getattr(row, "average_order_value"))
        ]
        if len(averages) >= 2:
            highest_order = max(averages, key=lambda row: (float(row.average_order_value), str(row.label)))
            lowest_order = min(averages, key=lambda row: (float(row.average_order_value), str(row.label)))
            if highest_order.label != lowest_order.label:
                lines.append(
                    f"{highest_order.label} has the highest average order value at {_money(float(highest_order.average_order_value))}. "
                    f"{lowest_order.label} has the lowest at {_money(float(lowest_order.average_order_value))}."
                )
    return tuple(lines)


def _share_phrase(row: object) -> str:
    share = getattr(row, "sales_share", None)
    if share is None or pd.isna(share):
        return ""
    return f" ({float(share):.1%} of selected sales)"


def _display_table(table: pd.DataFrame, *, include_orders: bool) -> pd.DataFrame:
    if table.empty:
        return pd.DataFrame()
    rows: list[dict[str, str]] = []
    for row in table.itertuples(index=False):
        record = {"Name": str(row.label), "Sales": _optional_money(getattr(row, "sales", None))}
        if hasattr(row, "profit"):
            record["Profit"] = _optional_money(getattr(row, "profit", None))
        if hasattr(row, "profit_margin"):
            record["Profit margin"] = _optional_percent(getattr(row, "profit_margin", None))
        if hasattr(row, "sales_share"):
            record["Sales contribution"] = _optional_percent(getattr(row, "sales_share", None))
        if include_orders and hasattr(row, "order_count"):
            orders = getattr(row, "order_count")
            record["Orders"] = "Unavailable" if orders is None or pd.isna(orders) else f"{int(orders):,}"
        if include_orders and hasattr(row, "average_order_value"):
            record["Average order value"] = _optional_money(getattr(row, "average_order_value", None))
        record["Order lines"] = f"{int(row.line_count):,}" if hasattr(row, "line_count") and not pd.isna(row.line_count) else "Unavailable"
        rows.append(record)
    return pd.DataFrame(rows)


def _comparison_csv(table: pd.DataFrame, *, include_orders: bool) -> str:
    if table.empty:
        return ""
    columns = ["label", "sales"]
    for name in ("profit", "profit_margin", "sales_share"):
        if name in table.columns:
            columns.append(name)
    if include_orders:
        for name in ("order_count", "average_order_value"):
            if name in table.columns:
                columns.append(name)
    if "line_count" in table.columns:
        columns.append("line_count")
    return table.loc[:, columns].to_csv(index=False)


def _optional_money(value: object) -> str:
    if value is None or pd.isna(value):
        return "Unavailable"
    return _money(float(value))


def _optional_percent(value: object) -> str:
    if value is None or pd.isna(value):
        return "Unavailable"
    return f"{float(value):.1%}"
