"""Customer analytics figures for one canonical order-line table.

The calculations come from the customer analytics engine. This module chooses
which of those results to show and does not replace their totals. It does not
import Streamlit or Plotly.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import pandas as pd

from dashboard.components.empty_selection import note_for_empty_selection
from dashboard.overview_data import ChartSeries, KpiValue, slice_by_order_date
from src.analytics.aggregates import format_currency, missing_profit_notice, summarise_lines
from src.analytics.explanations import EMPTY_EXPLANATION, Explanation, explain_customers
from src.analytics.customers import (
    CustomerOverview,
    RfmResult,
    ambiguous_orders,
    customer_orders,
    customer_performance,
    customer_rfm,
)
from src.analytics.input import AnalyticsDataError

DEFAULT_LIMIT = 10
_SEGMENT_ORDER = (
    "Champions",
    "Loyal Customers",
    "Potential Loyalists",
    "Recent Customers",
    "At Risk",
    "Hibernating",
    "Other Customers",
)
_ORDERS_ABSENT = "Order counts, repeat customers, and RFM need order_id. Order lines were not counted as orders."
CONTRIBUTION_DENOMINATOR_NOTE = (
    "Customer contribution percentages are calculated against all customers in the selected date range, "
    "not only the customers visible after the segment filter."
)
_PROFIT_CONTRIBUTION_NOTE = (
    "Profit contribution is customer profit divided by recorded profit for all customers in the selected dates. "
    "It is unavailable when that profit total is zero or negative."
)


@dataclass(frozen=True)
class CustomerModel:
    """KPIs, charts, tables, and CSV text for one filtered customer view."""

    kpis: tuple[KpiValue, ...]
    notes: tuple[str, ...]
    top_by_sales: ChartSeries | None
    top_by_profit: ChartSeries | None
    top_by_orders: ChartSeries | None
    sales_contribution: ChartSeries | None
    profit_contribution: ChartSeries | None
    frequency: ChartSeries | None
    segment_sizes: ChartSeries | None
    segment_sales: ChartSeries | None
    one_time_count: int | None
    repeat_count: int | None
    performance_table: pd.DataFrame
    contribution_table: pd.DataFrame
    rfm_table: pd.DataFrame
    orders_table: pd.DataFrame
    ambiguous_table: pd.DataFrame
    reference_label: str | None
    rfm_note: str | None
    segments: tuple[str, ...]
    customer_ids: tuple[str, ...]
    customer_labels: tuple[tuple[str, str], ...]
    performance_csv: str
    contribution_csv: str
    rfm_csv: str | None
    orders_csv: str | None
    ambiguous_csv: str | None
    insight: str | None = None
    explanation: Explanation = EMPTY_EXPLANATION


def customer_cache_key(
    dataset_id: str,
    start: date | None,
    end: date | None,
    segment: str | None,
    limit: int,
) -> str:
    """Return the cache key for one dataset, period, segment, and display limit."""
    start_text = "all" if start is None else start.isoformat()
    end_text = "all" if end is None else end.isoformat()
    return f"customers|{dataset_id}|{start_text}|{end_text}|{segment or ''}|{limit}"


def available_segments(frame: pd.DataFrame) -> tuple[str, ...]:
    """Return the RFM segment names present in a table, in engine order."""
    if "order_id" not in frame.columns:
        return ()
    try:
        return _segment_names(customer_rfm(frame))
    except AnalyticsDataError:
        return ()


def load_customers(
    cache: dict[str, object],
    dataset_id: str,
    frame: pd.DataFrame,
    start: date | None,
    end: date | None,
    segment: str | None,
    limit: int,
) -> CustomerModel:
    """Return a cached customer view, building it when the key is new."""
    key = customer_cache_key(dataset_id, start, end, segment, limit)
    found = cache.get(key)
    if isinstance(found, CustomerModel):
        return found
    model = build_customers(frame, start, end, segment, limit)
    cache[key] = model
    return model


def build_customers(
    frame: pd.DataFrame,
    start: date | None,
    end: date | None,
    segment: str | None = None,
    limit: int = DEFAULT_LIMIT,
) -> CustomerModel:
    """Build the customer page for the selected period and segment.

    RFM scores are calculated for the selected order dates. A segment filter
    keeps those scored customers and does not score them again. The reference
    date stays one day after the latest order date in the selected period.

    Args:
        frame: Canonical order lines. The object is not modified.
        start: First order date to include, or ``None`` when dates are not filtered.
        end: Last order date to include.
        segment: One RFM segment, or ``None`` for every segment.
        limit: Maximum customers in the ranking charts.

    Returns:
        KPI cards, charts, tables, and CSV text.
    """
    scoped = slice_by_order_date(frame, start, end) if start is not None and end is not None else frame.copy()
    count = limit if isinstance(limit, int) and limit >= 1 else DEFAULT_LIMIT
    has_orders = "order_id" in scoped.columns
    has_profit = "profit" in scoped.columns
    # One performance pass feeds rankings and KPIs. Avoid re-running top_customers*
    # helpers, each of which would rebuild the full customer pipeline.
    performance = customer_performance(scoped)
    orders = customer_orders(scoped) if has_orders else None
    rfm = customer_rfm(scoped) if has_orders else None
    ambiguous = ambiguous_orders(scoped)
    overview = _overview_from_performance(performance, scoped)
    sales_rank = performance.table
    profit_rank = (
        performance.table.loc[performance.table["profit"].notna()].sort_values(
            ["profit", "customer_id"],
            ascending=[False, True],
            kind="mergesort",
        )
        if has_profit and "profit" in performance.table.columns
        else None
    )
    order_rank = (
        performance.table.loc[performance.table["order_count"].notna()].sort_values(
            ["order_count", "customer_id"],
            ascending=[False, True],
            kind="mergesort",
        )
        if has_orders and "order_count" in performance.table.columns
        else None
    )

    segments = _segment_names(rfm)
    chosen = segment if segment in segments else None
    if chosen and rfm is not None:
        ids = set(rfm.table.loc[rfm.table["segment"].eq(chosen), "customer_id"].astype("string"))
        performance_table = performance.table.loc[performance.table["customer_id"].astype("string").isin(ids)].copy()
        contribution_table = performance.table.loc[performance.table["customer_id"].astype("string").isin(ids)].copy()
        rfm_table = rfm.table.loc[rfm.table["customer_id"].astype("string").isin(ids)].copy()
        sales_rank = sales_rank.loc[sales_rank["customer_id"].astype("string").isin(ids)].copy()
        if profit_rank is not None:
            profit_rank = profit_rank.loc[profit_rank["customer_id"].astype("string").isin(ids)].copy()
        if order_rank is not None:
            order_rank = order_rank.loc[order_rank["customer_id"].astype("string").isin(ids)].copy()
        order_table = _orders_for(orders, ids)
        overview = _overview_from_customers(performance_table, overview)
    else:
        performance_table = performance.table
        contribution_table = performance.table.copy()
        rfm_table = rfm.table if rfm is not None else pd.DataFrame()
        order_table = orders.orders if orders is not None else pd.DataFrame()

    shown_sales = sales_rank.head(count)
    shown_profit = None if profit_rank is None else profit_rank.head(count)
    shown_orders = None if order_rank is None else order_rank.head(count)
    one_time, repeat = _repeat_counts(performance_table)
    explanation_frame = scoped
    if chosen and rfm is not None and "customer_id" in scoped.columns:
        explanation_frame = scoped.loc[scoped["customer_id"].astype("string").isin(ids)].copy()
    return CustomerModel(
        kpis=_kpis(overview, performance_table, has_orders),
        notes=tuple(_notes(frame, scoped, start, end, chosen, overview, rfm)),
        top_by_sales=_customer_chart(shown_sales, "sales", "Top customers by sales", "Sales", "#1F6FEB"),
        top_by_profit=_customer_chart(shown_profit, "profit", "Top customers by profit", "Profit", "#16345C"),
        top_by_orders=_customer_chart(shown_orders, "order_count", "Top customers by orders", "Orders", "#1F6FEB"),
        sales_contribution=_share_chart(
            shown_sales,
            "sales_share",
            "Sales contribution",
            "Sales contribution",
            CONTRIBUTION_DENOMINATOR_NOTE,
        ),
        profit_contribution=_share_chart(
            shown_profit,
            "profit_share",
            "Profit contribution",
            "Profit contribution",
            _PROFIT_CONTRIBUTION_NOTE,
        ),
        frequency=_frequency_chart(performance_table),
        segment_sizes=_segment_chart(rfm_table, "customers", "Customers by segment", "Customers"),
        segment_sales=_segment_chart(rfm_table, "monetary", "Sales by segment", "Sales"),
        one_time_count=one_time,
        repeat_count=repeat,
        performance_table=performance_table,
        contribution_table=contribution_table,
        rfm_table=rfm_table,
        orders_table=order_table,
        ambiguous_table=ambiguous,
        reference_label=_reference_label(rfm),
        rfm_note=None if rfm is None else rfm.note,
        segments=segments,
        customer_ids=tuple(str(value) for value in performance_table["customer_id"]) if "customer_id" in performance_table.columns else (),
        customer_labels=tuple(_customer_choices(performance_table)),
        performance_csv=performance_table.to_csv(index=False),
        contribution_csv=contribution_table.to_csv(index=False),
        rfm_csv=None if rfm is None else rfm_table.to_csv(index=False),
        orders_csv=None if orders is None else order_table.to_csv(index=False),
        ambiguous_csv=ambiguous.to_csv(index=False),
        insight=_insight(overview, performance_table),
        explanation=explain_customers(explanation_frame, overview=overview),
    )


def orders_for_customer(orders: pd.DataFrame, customer_id: str) -> pd.DataFrame:
    """Return one customer's unambiguous orders from the engine order table."""
    if orders.empty or "customer_id" not in orders.columns:
        return orders.iloc[0:0].copy()
    return orders.loc[orders["customer_id"].astype("string").eq(str(customer_id))].copy()


def _orders_for(orders: object, ids: set[str]) -> pd.DataFrame:
    if orders is None:
        return pd.DataFrame()
    table = orders.orders  # type: ignore[attr-defined]
    if table.empty:
        return table.copy()
    return table.loc[table["customer_id"].astype("string").isin(ids)].copy()


def _overview_from_performance(performance: object, scoped: pd.DataFrame) -> CustomerOverview:
    """Build headline KPIs from one performance table without a second facts pass."""
    table = performance.table  # type: ignore[attr-defined]
    totals = summarise_lines(scoped)
    count = len(table)
    identified_sales = _total(table, "sales") if count else None
    identified_profit = _total(table, "profit") if count and "profit" in table.columns else None
    average_sales = identified_sales / count if count and identified_sales is not None else None
    repeat_count = None
    repeat_share = None
    average_orders = None
    if "order_count" in table.columns and count and table["order_count"].notna().any():
        repeat_count = int(table["repeat_customer"].fillna(False).sum()) if "repeat_customer" in table.columns else None
        if repeat_count is not None:
            repeat_share = repeat_count / count
        average_orders = float(table["order_count"].sum()) / count
    return CustomerOverview(
        customer_count=count,
        sales_total=totals.sales_total,
        identified_sales=identified_sales,
        profit_total=totals.profit_total,
        identified_profit=identified_profit,
        average_sales_per_customer=average_sales,
        average_orders_per_customer=average_orders,
        repeat_customer_count=repeat_count,
        repeat_customer_share=repeat_share,
        unidentified_line_count=int(performance.unidentified_line_count),  # type: ignore[attr-defined]
        ambiguous_order_count=int(performance.ambiguous_order_count),  # type: ignore[attr-defined]
        note=performance.note,  # type: ignore[attr-defined]
    )


def _overview_from_customers(table: pd.DataFrame, period: CustomerOverview) -> CustomerOverview:
    count = len(table)
    identified_sales = _total(table, "sales") if count else None
    identified_profit = _total(table, "profit") if count and "profit" in table.columns else None
    average_sales = identified_sales / count if count and identified_sales is not None else None
    repeat_count = None
    repeat_share = None
    average_orders = None
    if "repeat_customer" in table.columns and count and table["order_count"].notna().any():
        repeat_count = int(table["repeat_customer"].fillna(False).sum())
        repeat_share = repeat_count / count
        average_orders = float(table["order_count"].sum()) / count
    return CustomerOverview(
        customer_count=count,
        sales_total=period.sales_total,
        identified_sales=identified_sales,
        profit_total=period.profit_total,
        identified_profit=identified_profit,
        average_sales_per_customer=average_sales,
        average_orders_per_customer=average_orders,
        repeat_customer_count=repeat_count,
        repeat_customer_share=repeat_share,
        unidentified_line_count=period.unidentified_line_count,
        ambiguous_order_count=period.ambiguous_order_count,
        note=period.note,
    )


def _kpis(overview: CustomerOverview, table: pd.DataFrame, has_orders: bool) -> tuple[KpiValue, ...]:
    customers = KpiValue("Total Identified Customers", f"{overview.customer_count:,}", True, None)
    sales = _money_kpi(
        "Total Sales Attributed to Identified Customers",
        overview.identified_sales,
        absent_note="No identified customer is in the selected filters.",
    )
    average_sales = _money_kpi(
        "Average Customer Sales",
        overview.average_sales_per_customer,
        absent_note="Average customer sales needs at least one identified customer.",
    )
    if not has_orders or overview.average_orders_per_customer is None:
        average_orders = KpiValue("Average Orders per Customer", "Unavailable", False, _ORDERS_ABSENT)
        repeat = KpiValue("Repeat Customer Count", "Unavailable", False, _ORDERS_ABSENT)
        repeat_share = KpiValue("Repeat Customer Percentage", "Unavailable", False, _ORDERS_ABSENT)
        order_value = KpiValue("Average Customer Order Value", "Unavailable", False, _ORDERS_ABSENT)
    else:
        average_orders = KpiValue("Average Orders per Customer", f"{overview.average_orders_per_customer:,.2f}", True, None)
        repeat = KpiValue(
            "Repeat Customer Count",
            "Unavailable" if overview.repeat_customer_count is None else f"{overview.repeat_customer_count:,}",
            overview.repeat_customer_count is not None,
            None if overview.repeat_customer_count is not None else _ORDERS_ABSENT,
        )
        share = overview.repeat_customer_share
        repeat_share = (
            KpiValue("Repeat Customer Percentage", "Unavailable", False, _ORDERS_ABSENT)
            if share is None
            else KpiValue("Repeat Customer Percentage", f"{share:.1%}", True, None)
        )
        order_value = _money_kpi(
            "Average Customer Order Value",
            _average_order_value(table),
            absent_note="Average customer order value needs at least one unambiguous order.",
        )
    return (customers, sales, average_sales, average_orders, repeat, repeat_share, order_value)


def _average_order_value(table: pd.DataFrame) -> float | None:
    if table.empty or "order_count" not in table.columns or "order_sales" not in table.columns:
        return None
    counts = table["order_count"]
    if not counts.notna().any() or float(counts.fillna(0).sum()) == 0:
        return None
    sales = _total(table, "order_sales")
    if sales is None:
        return None
    return sales / float(counts.fillna(0).sum())


def _repeat_counts(table: pd.DataFrame) -> tuple[int | None, int | None]:
    if table.empty or "repeat_customer" not in table.columns or not table["order_count"].notna().any():
        return None, None
    repeat = int(table["repeat_customer"].fillna(False).sum())
    return len(table) - repeat, repeat


def _notes(
    frame: pd.DataFrame,
    scoped: pd.DataFrame,
    start: date | None,
    end: date | None,
    segment: str | None,
    overview: CustomerOverview,
    rfm: RfmResult | None,
) -> list[str]:
    notes: list[str] = []
    if start is not None and end is not None:
        notes.append(f"Selected order dates: {start:%d %b %Y} to {end:%d %b %Y}.")
        missing = int(frame["order_date"].isna().sum()) if "order_date" in frame.columns else 0
        if missing == 1:
            notes.append("1 line has no order date and is outside this range.")
        elif missing:
            notes.append(f"{missing:,} lines have no order date and are outside this range.")
    if segment:
        notes.append(
            f"Customer segment: {segment}. RFM scores were calculated for the selected dates and were not recalculated for this segment. "
            f"{CONTRIBUTION_DENOMINATOR_NOTE}"
        )
    else:
        notes.append(CONTRIBUTION_DENOMINATOR_NOTE)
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
    if overview.note:
        notes.append(overview.note)
    if rfm is not None and rfm.reference_date is not None:
        notes.append(_reference_label(rfm) or "")
    return [note for note in notes if note]


def _reference_label(rfm: RfmResult | None) -> str | None:
    if rfm is None:
        return "RFM needs order_id. Order lines were not counted as orders."
    if rfm.reference_date is None:
        return "No RFM reference date was set because no order date is recorded in the selected period."
    shown = rfm.reference_date.date()
    return (
        f"RFM reference date: {shown:%d %b %Y}. "
        "It is one day after the latest order date in the selected period."
    )


def _segment_names(rfm: RfmResult | None) -> tuple[str, ...]:
    if rfm is None or rfm.table.empty or "segment" not in rfm.table.columns:
        return ()
    present = set(rfm.table["segment"].dropna().astype("string"))
    return tuple(name for name in _SEGMENT_ORDER if name in present)


def _customer_choices(table: pd.DataFrame) -> list[tuple[str, str]]:
    choices: list[tuple[str, str]] = []
    if table.empty or "customer_id" not in table.columns:
        return choices
    for row in table.to_dict(orient="records"):
        customer_id = str(row["customer_id"])
        choices.append((customer_id, _customer_label(row)))
    return choices


def _customer_chart(
    table: pd.DataFrame | None,
    measure: str,
    title: str,
    y_title: str,
    color: str,
) -> ChartSeries | None:
    if table is None or table.empty or measure not in table.columns:
        return None
    labels: list[str] = []
    values: list[float] = []
    for row in table.to_dict(orient="records"):
        value = row.get(measure)
        if value is None or pd.isna(value):
            continue
        labels.append(_customer_label(row))
        values.append(float(value))
    if not labels:
        return None
    conflicted = any(_flag(row.get("name_conflict")) for row in table.to_dict(orient="records"))
    return ChartSeries(
        title=title,
        kind="bar",
        x=tuple(reversed(labels)),
        y=tuple(reversed(values)),
        x_title="Customer",
        y_title=y_title,
        color=color,
        hover=tuple("" for _ in labels),
        note="A customer id with more than one name is labeled with the id. The names were not combined." if conflicted else None,
        y_format="currency" if measure in {"sales", "profit"} else "number",
    )


def _share_chart(
    table: pd.DataFrame | None,
    measure: str,
    title: str,
    y_title: str,
    note: str,
) -> ChartSeries | None:
    chart = _customer_chart(table, measure, title, y_title, "#1F6FEB")
    if chart is None:
        return None
    return ChartSeries(
        title=chart.title,
        kind="column",
        x=tuple(reversed(chart.x)),
        y=tuple(reversed(chart.y)),
        x_title="Customer",
        y_title=y_title,
        color="#1F6FEB",
        hover=chart.hover,
        note=note,
        y_format="percent",
    )


def _frequency_chart(table: pd.DataFrame) -> ChartSeries | None:
    if table.empty or "order_count" not in table.columns or not table["order_count"].notna().any():
        return None
    counts = table["order_count"].dropna().astype(int).value_counts().sort_index()
    labels = tuple(str(value) for value in counts.index)
    values = tuple(float(value) for value in counts.to_numpy())
    return ChartSeries(
        title="Orders per customer",
        kind="column",
        x=labels,
        y=values,
        x_title="Unambiguous orders",
        y_title="Customers",
        color="#1F6FEB",
        hover=tuple("" for _ in labels),
        note="Each customer is counted once. The order count is unambiguous orders, not order lines.",
    )


def _segment_chart(table: pd.DataFrame, measure: str, title: str, y_title: str) -> ChartSeries | None:
    if table.empty or "segment" not in table.columns:
        return None
    labels: list[str] = []
    values: list[float] = []
    for name in _SEGMENT_ORDER:
        rows = table.loc[table["segment"].astype("string").eq(name)]
        if rows.empty:
            continue
        if measure == "monetary" and "monetary" in rows.columns:
            total = rows["monetary"].sum(min_count=1)
            if pd.isna(total):
                continue
            amount = float(total)
        else:
            amount = float(len(rows))
        labels.append(name)
        values.append(amount)
    if not labels or len(labels) != len(values):
        return None
    return ChartSeries(
        title=title,
        kind="bar",
        x=tuple(reversed(labels)),
        y=tuple(reversed(values)),
        x_title="Segment",
        y_title=y_title,
        color="#16345C",
        hover=tuple("" for _ in labels),
        note="Segments and scores come from the customer engine. The scoring rules were not changed.",
        y_format="currency" if measure == "monetary" else "number",
    )


def _customer_label(row: dict[str, object]) -> str:
    customer_id = str(row.get("customer_id"))
    name = row.get("customer_name")
    if name is None or pd.isna(name) or _flag(row.get("name_conflict")):
        return customer_id
    return f"{customer_id} · {name}"


def _insight(overview: CustomerOverview, table: pd.DataFrame) -> str:
    sentences = ["Customer names in this sample are dataset labels, not identified real people."]
    if overview.repeat_customer_share is not None:
        sentences.append(
            f"{overview.repeat_customer_share:.1%} of identified customers have more than one order in this selection."
        )
    if not table.empty and {"sales", "profit", "customer_id"} <= set(table.columns):
        sales_rows = table.loc[table["sales"].notna()]
        profit_rows = table.loc[table["profit"].notna()]
        if not sales_rows.empty and not profit_rows.empty:
            sales_lead = sales_rows.sort_values(["sales", "customer_id"], ascending=[False, True], kind="mergesort").iloc[0]
            profit_lead = profit_rows.sort_values(["profit", "customer_id"], ascending=[False, True], kind="mergesort").iloc[0]
            if str(sales_lead["customer_id"]) != str(profit_lead["customer_id"]):
                sentences.append(
                    "The customer with the highest sales in this selection is not the customer with the highest profit."
                )
    return " ".join(sentences)


def _money_kpi(label: str, value: float | None, *, absent_note: str) -> KpiValue:
    if value is None:
        return KpiValue(label, "Unavailable", False, absent_note)
    return KpiValue(label, format_currency(value), True, None)


def _total(table: pd.DataFrame, column: str) -> float | None:
    if column not in table.columns or not table[column].notna().any():
        return None
    return float(table[column].sum(min_count=1))


def _flag(value: object) -> bool:
    if value is None or pd.isna(value):
        return False
    return bool(value)
