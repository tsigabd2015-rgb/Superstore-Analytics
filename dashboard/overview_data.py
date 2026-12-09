"""Executive overview figures for one canonical order-line table.

The calculations come from the analytics engines. This module chooses which
of those results to show and does not replace their totals. It does not import
Streamlit or Plotly.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import pandas as pd

from dashboard.components.empty_selection import DATE_EMPTY_NOTE
from dashboard.design import ACCENT, NAVY
from src.analytics.aggregates import (
    AVERAGE_DISCOUNT_DEFINITION,
    AVERAGE_ORDER_VALUE_DEFINITION,
    PROFIT_MARGIN_DEFINITION,
    aggregate_by_order_date,
    format_currency,
    missing_profit_notice,
    summarise_lines,
)
from src.analytics.capabilities import available_capability_names
from src.analytics.explanations import EMPTY_EXPLANATION, Explanation, explain_overview
from src.analytics.customers import top_customers
from src.analytics.discounts import discount_overview
from src.analytics.products import category_performance, top_products
from src.analytics.regions import regional_performance
from src.analytics.sales import sales_by_period

PERIOD_CHOICES: tuple[tuple[str, str], ...] = (
    ("Daily", "day"),
    ("Monthly", "month"),
    ("Quarterly", "quarter"),
    ("Yearly", "year"),
)
DEFAULT_PERIOD = "month"
EXECUTIVE_LIMIT = 8

_PROFIT_ABSENT = "Profit was not recorded. It is not calculated from cost."
_ORDERS_ABSENT = "Unique orders need order_id. Order lines were not counted as orders."


class OverviewRangeError(ValueError):
    """The selected order-date range cannot be applied."""


@dataclass(frozen=True)
class KpiValue:
    """One executive measure. ``available`` is false when it cannot be calculated."""

    label: str
    value: str
    available: bool
    note: str | None = None


@dataclass(frozen=True)
class ChartSeries:
    """Labels and values for one chart. Missing periods are not included."""

    title: str
    kind: str
    x: tuple[str, ...]
    y: tuple[float, ...]
    x_title: str
    y_title: str
    color: str
    hover: tuple[str, ...]
    note: str | None = None
    y_format: str = "number"
    y_secondary: tuple[float, ...] = ()
    secondary_name: str = ""
    wide: bool = False


@dataclass(frozen=True)
class OverviewModel:
    """KPIs and chart data for one dataset and date range."""

    kpis: tuple[KpiValue, ...]
    trend: ChartSeries | None
    charts: tuple[ChartSeries, ...]
    notes: tuple[str, ...]
    omitted: tuple[str, ...]
    secondary: tuple[KpiValue, ...] = ()
    insight: str | None = None
    profit_trend: ChartSeries | None = None
    summary_csv: str = ""
    explanation: Explanation = EMPTY_EXPLANATION


def order_date_bounds(frame: pd.DataFrame) -> tuple[date, date] | None:
    """Return the earliest and latest recorded order dates."""
    if "order_date" not in frame.columns:
        return None
    observed = frame["order_date"].dropna()
    if observed.empty:
        return None
    normalized = _normalize_dates(observed)
    return normalized.min().date(), normalized.max().date()


def slice_by_order_date(frame: pd.DataFrame, start: date, end: date) -> pd.DataFrame:
    """Return a copy of the lines whose order date falls inside the range.

    The caller's frame is not modified. Lines with no order date are left out.
    The start and end dates are included.

    Raises:
        OverviewRangeError: ``end`` is earlier than ``start``.
    """
    if start > end:
        raise OverviewRangeError("The end date is before the start date.")
    if "order_date" not in frame.columns:
        return frame.iloc[0:0].copy()
    normalized = _normalize_dates(frame["order_date"])
    start_stamp = pd.Timestamp(start)
    end_stamp = pd.Timestamp(end)
    mask = normalized.notna() & normalized.ge(start_stamp) & normalized.le(end_stamp)
    return frame.loc[mask].copy()


def overview_cache_key(dataset_id: str, start: date, end: date, period: str) -> str:
    """Return the cache key for one dataset, date range, and trend period."""
    return f"overview|{dataset_id}|{start.isoformat()}|{end.isoformat()}|{period}"


def load_overview(
    cache: dict[str, object],
    dataset_id: str,
    frame: pd.DataFrame,
    start: date,
    end: date,
    period: str,
) -> OverviewModel:
    """Return a cached overview, building it when the key is new.

    The cache stores plain results, not widgets or charts. A different dataset
    id, date range, or period is a different entry.
    """
    key = overview_cache_key(dataset_id, start, end, period)
    found = cache.get(key)
    if isinstance(found, OverviewModel):
        return found
    model = build_overview(frame, start, end, period)
    cache[key] = model
    return model


def build_overview(frame: pd.DataFrame, start: date, end: date, period: str) -> OverviewModel:
    """Build executive figures for the selected order dates.

    Args:
        frame: Canonical order lines. The object is not modified.
        start: First order date to include.
        end: Last order date to include.
        period: ``day``, ``month``, ``quarter``, or ``year``.

    Returns:
        KPI cards, the sales trend, and the breakdowns the columns support.
    """
    if period not in {choice for _label, choice in PERIOD_CHOICES}:
        period = DEFAULT_PERIOD
    scoped = slice_by_order_date(frame, start, end)
    notes = _range_notes(frame, scoped, start, end)
    kpis = _kpis(scoped)
    secondary = _secondary(scoped)
    trend = _trend(scoped, period)
    return OverviewModel(
        kpis=kpis,
        trend=trend,
        charts=tuple(_breakdowns(scoped)),
        notes=tuple(notes),
        omitted=tuple(_omitted(frame)),
        secondary=secondary,
        insight=_insight(scoped),
        profit_trend=_profit_trend(scoped, period, trend),
        summary_csv=_summary_csv(kpis, secondary),
        explanation=explain_overview(scoped),
    )


def _kpis(frame: pd.DataFrame) -> tuple[KpiValue, ...]:
    totals = summarise_lines(frame)
    empty = frame.empty
    has_sales = "sales" in frame.columns
    has_profit = "profit" in frame.columns
    has_orders = "order_id" in frame.columns
    sales = _measure(
        "Total Sales",
        totals.sales_total,
        present=has_sales,
        empty=empty,
        absent_note="Sales is not in this dataset.",
    )
    profit = _measure(
        "Total Profit",
        totals.profit_total,
        present=has_profit,
        empty=empty,
        absent_note=_PROFIT_ABSENT,
    )
    margin_value, margin_note = totals.profit_margin, totals.margin_note
    if margin_value is None:
        margin = KpiValue("Profit Margin", "Unavailable", False, margin_note)
    else:
        margin = KpiValue("Profit Margin", f"{margin_value:.1%}", True, PROFIT_MARGIN_DEFINITION)
    if not has_orders:
        orders = KpiValue("Total Orders", "Unavailable", False, _ORDERS_ABSENT)
        average = KpiValue("Average Order Value", "Unavailable", False, _ORDERS_ABSENT)
    elif totals.order_count == 0 or totals.average_order_value is None:
        orders = KpiValue("Total Orders", "0", True, "No order id was recorded in this date range.")
        average = KpiValue(
            "Average Order Value",
            "Unavailable",
            False,
            "Average order value needs at least one order with an order id.",
        )
    else:
        orders = KpiValue("Total Orders", f"{totals.order_count:,}", True, None)
        average = KpiValue(
            "Average Order Value",
            _money(totals.average_order_value),
            True,
            AVERAGE_ORDER_VALUE_DEFINITION,
        )
    return (sales, profit, margin, orders, average, _discount_kpi(frame))


def _secondary(frame: pd.DataFrame) -> tuple[KpiValue, ...]:
    totals = summarise_lines(frame)
    lines = KpiValue("Total Order Lines", f"{totals.line_count:,}", True, None)
    notice = missing_profit_notice(
        totals.profit_missing_count,
        totals.profit_recorded_count,
        totals.line_count,
    )
    if notice is None:
        return (lines,)
    share = "Unavailable" if totals.profit_missing_share is None else f"{totals.profit_missing_share:.1%}"
    return (
        lines,
        KpiValue("Order Lines with Missing Profit", f"{totals.profit_missing_count:,}", True, notice),
        KpiValue(
            "Order Lines with Recorded Profit",
            f"{totals.profit_recorded_count:,}",
            True,
            "A recorded profit of zero is included. Missing and non-finite profit are not.",
        ),
        KpiValue(
            "Missing Profit Coverage",
            share,
            totals.profit_missing_share is not None,
            "Order lines with missing or non-finite profit, divided by all order lines in the selection.",
        ),
    )


def _discount_kpi(frame: pd.DataFrame) -> KpiValue:
    if "discount" not in frame.columns or "sales" not in frame.columns:
        return KpiValue("Average Discount", "Unavailable", False, "Discount is not in this dataset.")
    overview = discount_overview(frame)
    if overview.average_discount is None:
        return KpiValue("Average Discount", "Unavailable", False, AVERAGE_DISCOUNT_DEFINITION)
    return KpiValue(
        "Average Discount",
        _discount_rate(overview.average_discount),
        True,
        AVERAGE_DISCOUNT_DEFINITION,
    )


def _measure(label: str, total: float | None, *, present: bool, empty: bool, absent_note: str) -> KpiValue:
    if not present:
        return KpiValue(label, "Unavailable", False, absent_note)
    if total is None:
        note = DATE_EMPTY_NOTE if empty else "This measure could not be calculated."
        return KpiValue(label, "Unavailable", False, note)
    return KpiValue(label, _money(total), True, None)


def _calendar_status(period: str, incomplete: bool | None) -> str:
    if period == "year":
        if incomplete:
            return "Partial calendar year"
        return "Complete calendar year"
    if incomplete:
        return "Incomplete period"
    return "Observed period"


def _trend(frame: pd.DataFrame, period: str) -> ChartSeries | None:
    if "sales" not in available_capability_names(frame):
        return None
    summary = sales_by_period(frame, period=period)
    dated = summary.loc[summary["period"].ne("Undated")]
    labels: list[str] = []
    values: list[float] = []
    hover: list[str] = []
    incomplete = False
    for row in dated.itertuples(index=False):
        if pd.isna(row.sales):
            continue
        labels.append(str(row.period))
        values.append(float(row.sales))
        status = _calendar_status(period, bool(row.incomplete) if pd.notna(row.incomplete) else None)
        if status == "Partial calendar year" or (period != "year" and bool(row.incomplete)):
            incomplete = True
        hover.append(status)
    if not labels:
        return None
    note = "Only periods with recorded order dates are shown. Missing periods are not added."
    if incomplete and period == "year":
        note += " A partial calendar year does not cover 1 January through 31 December. Orders in all 12 months do not make a year complete."
    elif incomplete:
        note += " An incomplete period does not cover its full calendar span."
    return ChartSeries(
        title="Sales trend",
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


def _breakdowns(frame: pd.DataFrame) -> list[ChartSeries]:
    charts: list[ChartSeries] = []
    if "category" in frame.columns and "sales" in frame.columns:
        categories = category_performance(frame).table
        comparison = _comparison(categories, "category", "category")
        if comparison is not None:
            charts.append(comparison)
    if "region" in frame.columns and "sales" in frame.columns:
        regions = regional_performance(frame).table
        labeled = _region_labels(regions)
        comparison = _comparison(labeled, "label", "region")
        if comparison is not None:
            charts.append(comparison)
    if "sales" in frame.columns and ({"product_id", "product_name"} & set(frame.columns)):
        products = top_products(frame, limit=EXECUTIVE_LIMIT)
        product_chart = _rank_bar(products, _product_label, "Top products by sales", "Product")
        if product_chart is not None:
            charts.append(product_chart)
    if "customer" in available_capability_names(frame):
        customers = top_customers(frame, limit=EXECUTIVE_LIMIT)
        customer_chart = _rank_bar(customers, _customer_label, "Top customers by sales", "Customer")
        if customer_chart is not None:
            charts.append(customer_chart)
    return charts


def _comparison(table: pd.DataFrame, key: str, noun: str) -> ChartSeries | None:
    named = table.loc[table[key].notna()].copy() if key in table.columns else table.iloc[0:0]
    if "profit" not in table.columns:
        return _bar(named, key, "sales", f"Sales by {noun}", noun, "Sales", ACCENT)
    both = named.loc[named["sales"].notna() & named["profit"].notna()] if "sales" in named.columns else named.iloc[0:0]
    if both.empty:
        return _bar(named, key, "sales", f"Sales by {noun}", noun, "Sales", ACCENT)
    ranked = both.sort_values(["sales", key], ascending=[False, True], kind="mergesort")
    shown = ranked.head(12)
    labels = tuple(reversed(tuple(str(value) for value in shown[key])))
    sales = tuple(reversed(tuple(float(value) for value in shown["sales"])))
    profit = tuple(reversed(tuple(float(value) for value in shown["profit"])))
    note = None
    if len(ranked) > len(shown):
        note = f"Showing 12 of {len(ranked)} {noun} values, highest sales first."
    return ChartSeries(
        f"Sales and profit by {noun}",
        "bar",
        labels,
        sales,
        noun.capitalize(),
        "Sales",
        ACCENT,
        tuple("" for _ in labels),
        note,
        "currency",
        profit,
        "Profit",
        True,
    )


def _bar(
    table: pd.DataFrame,
    key: str,
    measure: str,
    title: str,
    x_title: str,
    y_title: str,
    color: str,
) -> ChartSeries | None:
    if table.empty or measure not in table.columns:
        return None
    ranked = table.loc[table[measure].notna()].sort_values([measure, key], ascending=[False, True], kind="mergesort")
    if ranked.empty:
        return None
    shown = ranked.head(12)
    labels = tuple(str(value) for value in shown[key])
    values = tuple(float(value) for value in shown[measure])
    # Horizontal bars draw the first row at the bottom, so reverse for a top rank.
    labels = tuple(reversed(labels))
    values = tuple(reversed(values))
    note = None
    if len(ranked) > len(shown):
        note = f"Showing 12 of {len(ranked)} {x_title.lower()} values, highest {y_title.lower()} first."
    money = y_title in {"Sales", "Profit"}
    return ChartSeries(
        title,
        "bar",
        labels,
        values,
        x_title,
        y_title,
        color,
        tuple("" for _ in labels),
        note,
        "currency" if money else "number",
    )


def _rank_bar(
    table: pd.DataFrame,
    label_for,
    title: str,
    x_title: str,
) -> ChartSeries | None:
    if table.empty or "sales" not in table.columns:
        return None
    ranked = table.loc[table["sales"].notna()]
    if ranked.empty:
        return None
    labels = tuple(label_for(row) for row in ranked.to_dict(orient="records"))
    values = tuple(float(value) for value in ranked["sales"])
    return ChartSeries(
        title,
        "bar",
        tuple(reversed(labels)),
        tuple(reversed(values)),
        x_title,
        "Sales",
        ACCENT,
        tuple("" for _ in labels),
        None,
        "currency",
    )


def _region_labels(table: pd.DataFrame) -> pd.DataFrame:
    labeled = table.copy()
    if "country" in labeled.columns and "region" in labeled.columns:
        labels = []
        for row in labeled.itertuples(index=False):
            region = getattr(row, "region")
            country = getattr(row, "country")
            if pd.isna(region):
                labels.append(pd.NA)
            elif pd.isna(country):
                labels.append(str(region))
            else:
                labels.append(f"{country} / {region}")
        labeled["label"] = labels
    elif "region" in labeled.columns:
        labeled["label"] = labeled["region"]
    return labeled


def _flag(value: object) -> bool:
    if value is None or pd.isna(value):
        return False
    return bool(value)


def _product_label(row: dict[str, object]) -> str:
    conflict = _flag(row.get("name_conflict"))
    name = row.get("product_name")
    if name is not None and not pd.isna(name) and not conflict:
        return str(name)
    identity = row.get("product_id")
    if identity is not None and not pd.isna(identity):
        return str(identity)
    return str(name)


def _customer_label(row: dict[str, object]) -> str:
    conflict = _flag(row.get("name_conflict"))
    name = row.get("customer_name")
    if name is not None and not pd.isna(name) and not conflict:
        return str(name)
    return str(row.get("customer_id"))


def _omitted(frame: pd.DataFrame) -> list[str]:
    messages: list[str] = []
    if "category" not in frame.columns:
        messages.append("Category is not in this dataset.")
    if "profit" not in frame.columns:
        messages.append("Profit was not recorded, so profit breakdowns are omitted.")
    if "region" not in frame.columns:
        messages.append("Region is not in this dataset.")
    if not ({"product_id", "product_name"} & set(frame.columns)):
        messages.append("Product fields are not in this dataset.")
    if "customer" not in available_capability_names(frame):
        messages.append("Customer analysis needs customer_id, order_date, and sales.")
    return messages


def _range_notes(frame: pd.DataFrame, scoped: pd.DataFrame, start: date, end: date) -> list[str]:
    notes = [f"Selected order dates: {start:%d %b %Y} to {end:%d %b %Y}."]
    if "order_date" in frame.columns:
        undated = int(frame["order_date"].isna().sum())
        if undated == 1:
            notes.append("1 line has no order date and is outside this range.")
        elif undated > 1:
            notes.append(f"{undated:,} lines have no order date and are outside this range.")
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


def _normalize_dates(values: pd.Series) -> pd.Series:
    converted = pd.to_datetime(values)
    if getattr(converted.dt, "tz", None) is not None:
        converted = converted.dt.tz_convert(None)
    return converted.dt.normalize()


def _insight(frame: pd.DataFrame) -> str | None:
    if frame.empty:
        return None
    sentences = [sentence for sentence in (_category_insight(frame), _region_insight(frame)) if sentence]
    if not sentences:
        return None
    return " ".join(sentences)


def _category_insight(frame: pd.DataFrame) -> str | None:
    if "category" not in frame.columns or "sales" not in frame.columns:
        return None
    table = category_performance(frame).table
    named = table.loc[table["category"].notna()] if "category" in table.columns else table.iloc[0:0]
    sales_rows = named.loc[named["sales"].notna()] if "sales" in named.columns else named.iloc[0:0]
    if sales_rows.empty:
        return None
    sales_lead = sales_rows.sort_values(["sales", "category"], ascending=[False, True], kind="mergesort").iloc[0]
    sales_name = str(sales_lead["category"])
    sales_text = _money(float(sales_lead["sales"]))
    if "profit" not in named.columns or not named["profit"].notna().any():
        return f"{sales_name} has the highest category sales at {sales_text}."
    profit_rows = named.loc[named["profit"].notna()]
    profit_lead = profit_rows.sort_values(["profit", "category"], ascending=[False, True], kind="mergesort").iloc[0]
    profit_name = str(profit_lead["category"])
    profit_text = _money(float(profit_lead["profit"]))
    if profit_name == sales_name:
        return (
            f"{profit_name} leads category profit at {profit_text} and category sales at {sales_text}."
        )
    return (
        f"{profit_name} has the highest category profit at {profit_text}, "
        f"while {sales_name} has the highest category sales at {sales_text}."
    )


def _region_insight(frame: pd.DataFrame) -> str | None:
    if "region" not in frame.columns or "sales" not in frame.columns:
        return None
    labeled = _region_labels(regional_performance(frame).table)
    if "label" not in labeled.columns or "sales" not in labeled.columns:
        return None
    sales_rows = labeled.loc[labeled["label"].notna() & labeled["sales"].notna()]
    if sales_rows.empty:
        return None
    lead = sales_rows.sort_values(["sales", "label"], ascending=[False, True], kind="mergesort").iloc[0]
    return f"{lead['label']} has the highest regional sales at {_money(float(lead['sales']))}."


def _summary_csv(kpis: tuple[KpiValue, ...], secondary: tuple[KpiValue, ...]) -> str:
    rows = [{"measure": item.label, "value": item.value} for item in (*kpis, *secondary)]
    return pd.DataFrame(rows).to_csv(index=False)


def _discount_rate(value: float) -> str:
    text = f"{value:.6f}".rstrip("0").rstrip(".")
    return text or "0"


def _money(value: float) -> str:
    return format_currency(value)
