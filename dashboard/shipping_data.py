"""Shipping analytics figures for one canonical order-line table.

The calculations come from the shipping analytics engine. This module chooses
which of those results to show and does not replace their totals. It does not
import Streamlit or Plotly. Duration remains order date to ship date, in
calendar days.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import pandas as pd

from dashboard.components.empty_selection import note_for_empty_selection
from dashboard.overview_data import ChartSeries, KpiValue, slice_by_order_date
from src.analytics.aggregates import PROFIT_MARGIN_DEFINITION, missing_profit_notice, summarise_lines
from src.analytics.explanations import EMPTY_EXPLANATION, Explanation, explain_shipping
from src.analytics.shipping import (
    DEFAULT_THRESHOLD_DAYS,
    shipping_by_customer_segment,
    shipping_by_region,
    shipping_delay_analysis,
    shipping_duration_distribution,
    shipping_mode_performance,
    shipping_overview,
)

_ORDERS_ABSENT = "Unique orders need order_id. Lines were not counted as orders."
_DURATION_NOTE = (
    "Duration is ship date minus order date, in calendar days. "
    "It is not a delivery time, and no delivery date or expected ship date was created."
)
_CAUSE_NOTE = "These figures describe the recorded lines. They do not show that a shipping mode caused the profit."
_THRESHOLD_NOTE = (
    "The threshold is a user-defined analytical benchmark. "
    "It is not a carrier commitment, and neither group means a shipment was late."
)
_GROUP_LABELS = {"within_threshold": "Within threshold", "above_threshold": "Above threshold"}


@dataclass(frozen=True)
class ShippingModel:
    """KPIs, charts, tables, and CSV text for one filtered shipping view."""

    kpis: tuple[KpiValue, ...]
    notes: tuple[str, ...]
    duration_table: pd.DataFrame
    duration_note: str | None
    orders_by_duration: ChartSeries | None
    lines_by_duration: ChartSeries | None
    sales_by_duration: ChartSeries | None
    profit_by_duration: ChartSeries | None
    mode_table: pd.DataFrame
    mode_note: str | None
    split_mode_count: int
    orders_by_mode: ChartSeries | None
    sales_by_mode: ChartSeries | None
    margin_by_mode: ChartSeries | None
    duration_by_mode: ChartSeries | None
    threshold_days: int
    threshold_table: pd.DataFrame
    threshold_note: str | None
    above_share: float | None
    excluded_order_count: int | None
    excluded_sales: float | None
    default_thresholds: pd.DataFrame
    orders_by_threshold: ChartSeries | None
    sales_by_threshold: ChartSeries | None
    region_table: pd.DataFrame
    region_note: str | None
    region_sales: ChartSeries | None
    region_duration: ChartSeries | None
    segment_table: pd.DataFrame
    segment_note: str | None
    segment_sales: ChartSeries | None
    segment_duration: ChartSeries | None
    inconsistent_table: pd.DataFrame
    missing_order_date_orders: int | None
    missing_order_date_lines: int
    missing_ship_date_lines: int
    invalid_duration_lines: int
    inconsistent_order_count: int | None
    unidentified_line_count: int
    overview_csv: str
    duration_csv: str
    mode_csv: str
    threshold_csv: str
    region_csv: str
    segment_csv: str
    inconsistent_csv: str
    insight: str | None = None
    explanation: Explanation = EMPTY_EXPLANATION


def choice_values(frame: pd.DataFrame, column: str, start: date | None, end: date | None) -> tuple[str, ...]:
    """Return recorded values of one column inside the selected order dates."""
    scoped = slice_by_order_date(frame, start, end) if start is not None and end is not None else frame
    if column not in scoped.columns:
        return ()
    return tuple(sorted({str(value) for value in scoped[column].dropna().unique()}))


def shipping_cache_key(
    dataset_id: str,
    start: date | None,
    end: date | None,
    ship_mode: str | None,
    region: str | None,
    threshold_days: int,
) -> str:
    """Return the cache key for one dataset, filter, and threshold."""
    start_text = "all" if start is None else start.isoformat()
    end_text = "all" if end is None else end.isoformat()
    return (
        f"shipping|{dataset_id}|{start_text}|{end_text}|{ship_mode or ''}|{region or ''}|"
        f"{threshold_days}"
    )


def load_shipping(
    cache: dict[str, object],
    dataset_id: str,
    frame: pd.DataFrame,
    start: date | None,
    end: date | None,
    ship_mode: str | None,
    region: str | None,
    threshold_days: int,
) -> ShippingModel:
    """Return a cached shipping view, building it when the key is new."""
    key = shipping_cache_key(dataset_id, start, end, ship_mode, region, threshold_days)
    found = cache.get(key)
    if isinstance(found, ShippingModel):
        return found
    model = build_shipping(frame, start, end, ship_mode, region, threshold_days)
    cache[key] = model
    return model


def build_shipping(
    frame: pd.DataFrame,
    start: date | None,
    end: date | None,
    ship_mode: str | None = None,
    region: str | None = None,
    threshold_days: int = DEFAULT_THRESHOLD_DAYS,
) -> ShippingModel:
    """Build the shipping page for the selected filters and threshold.

    Args:
        frame: Canonical order lines. The object is not modified.
        start: First order date to include, or ``None`` when dates are not filtered.
        end: Last order date to include.
        ship_mode: One recorded ship mode, or ``None`` for every mode.
        region: One recorded region, or ``None`` for every region.
        threshold_days: Inclusive order-to-shipment cutoff in calendar days.

    Returns:
        KPI cards, charts, tables, and CSV text.
    """
    scoped, filter_notes = _scope(frame, start, end, ship_mode, region)
    cutoff = threshold_days if isinstance(threshold_days, int) and not isinstance(threshold_days, bool) and threshold_days >= 0 else DEFAULT_THRESHOLD_DAYS
    overview = shipping_overview(scoped)
    durations = shipping_duration_distribution(scoped)
    modes = shipping_mode_performance(scoped)
    threshold = shipping_delay_analysis(scoped, threshold_days=cutoff)
    regions = shipping_by_region(scoped)
    segments = shipping_by_customer_segment(scoped)
    threshold_table = _label_groups(threshold.table)
    return ShippingModel(
        kpis=_kpis(overview),
        notes=_notes(frame, scoped, start, end, ship_mode, region, filter_notes, overview.note, cutoff),
        duration_table=durations.table,
        duration_note=durations.note,
        orders_by_duration=_column(durations.table, "duration_days", "order_count", "Orders by duration", "Orders"),
        lines_by_duration=_column(durations.table, "duration_days", "line_count", "Lines by duration", "Order lines"),
        sales_by_duration=_column(durations.table, "duration_days", "sales", "Sales by duration", "Sales"),
        profit_by_duration=_column(durations.table, "duration_days", "profit", "Profit by duration", "Profit"),
        mode_table=modes.table,
        mode_note=modes.note,
        split_mode_count=modes.split_order_count,
        orders_by_mode=_column(modes.table, "ship_mode", "order_count", "Orders by ship mode", "Orders"),
        sales_by_mode=_column(modes.table, "ship_mode", "sales", "Sales by ship mode", "Sales"),
        margin_by_mode=_column(modes.table, "ship_mode", "profit_margin", "Profit margin by ship mode", "Profit margin", percent=True),
        duration_by_mode=_column(modes.table, "ship_mode", "average_order_duration_days", "Average duration by ship mode", "Calendar days"),
        threshold_days=threshold.threshold_days,
        threshold_table=threshold_table,
        threshold_note=threshold.note,
        above_share=threshold.above_threshold_order_share,
        excluded_order_count=threshold.excluded_order_count,
        excluded_sales=threshold.excluded_sales,
        default_thresholds=overview.thresholds,
        orders_by_threshold=_column(threshold_table, "group", "order_count", "Orders by threshold group", "Orders"),
        sales_by_threshold=_column(threshold_table, "group", "sales", "Sales by threshold group", "Sales"),
        region_table=regions.table,
        region_note=regions.note,
        region_sales=_column(regions.table, "region", "sales", "Sales by shipping region", "Sales"),
        region_duration=_column(regions.table, "region", "average_order_duration_days", "Average duration by region", "Calendar days"),
        segment_table=segments.table,
        segment_note=segments.note,
        segment_sales=_column(segments.table, "segment", "sales", "Sales by shipping segment", "Sales"),
        segment_duration=_column(segments.table, "segment", "average_order_duration_days", "Average duration by customer segment", "Calendar days"),
        inconsistent_table=overview.inconsistent_orders,
        missing_order_date_orders=overview.missing_order_date_order_count,
        missing_order_date_lines=overview.missing_order_date_line_count,
        missing_ship_date_lines=overview.missing_ship_date_line_count,
        invalid_duration_lines=overview.invalid_ship_date_line_count,
        inconsistent_order_count=overview.inconsistent_order_count,
        unidentified_line_count=overview.unidentified_line_count,
        overview_csv=_overview_csv(overview),
        duration_csv=durations.table.to_csv(index=False),
        mode_csv=modes.table.to_csv(index=False),
        threshold_csv=threshold_table.to_csv(index=False),
        region_csv=regions.table.to_csv(index=False),
        segment_csv=segments.table.to_csv(index=False),
        inconsistent_csv=overview.inconsistent_orders.to_csv(index=False),
        insight=_insight(modes.table, overview),
        explanation=explain_shipping(scoped),
    )


def _scope(
    frame: pd.DataFrame,
    start: date | None,
    end: date | None,
    ship_mode: str | None,
    region: str | None,
) -> tuple[pd.DataFrame, tuple[str, ...]]:
    notes: list[str] = []
    if start is not None and end is not None:
        in_range = slice_by_order_date(frame, start, end)
        if "order_id" in frame.columns:
            outside = frame.loc[~frame.index.isin(in_range.index) & frame["order_id"].notna(), "order_id"]
            partial = set(outside.unique())
            scoped = in_range.loc[in_range["order_id"].isna() | ~in_range["order_id"].isin(partial)].copy()
            if partial:
                notes.append(
                    f"{len(partial)} orders have a line outside the selected dates and were left out. "
                    "A partial order was not given a duration or ship mode."
                )
        else:
            scoped = in_range
        if "order_date" in frame.columns:
            undated = int(frame["order_date"].isna().sum())
            if undated:
                notes.append(f"{undated} lines have no order date and are outside the date range.")
    else:
        scoped = frame.copy()
    scoped, mode_note = _apply_value(scoped, "ship_mode", ship_mode)
    scoped, region_note = _apply_value(scoped, "region", region)
    notes.extend(note for note in (mode_note, region_note) if note)
    return scoped, tuple(notes)


def _apply_value(frame: pd.DataFrame, column: str, value: str | None) -> tuple[pd.DataFrame, str | None]:
    if not value or column not in frame.columns:
        return frame, None
    unstable = _unstable_orders(frame, column)
    if "order_id" in frame.columns and unstable:
        kept = frame.loc[frame["order_id"].isna() | ~frame["order_id"].isin(unstable)].copy()
    else:
        kept = frame
    kept = kept.loc[kept[column].astype("string").eq(value)].copy()
    if not unstable:
        return kept, None
    return kept, (
        f"{len(unstable)} orders have conflicting {column} values and were left out of this filter. "
        f"They were not assigned to {value}."
    )


def _unstable_orders(frame: pd.DataFrame, column: str) -> set[object]:
    if "order_id" not in frame.columns or column not in frame.columns:
        return set()
    located = frame.loc[frame["order_id"].notna(), ["order_id", column]]
    if located.empty:
        return set()
    distinct = located.groupby("order_id", sort=False)[column].nunique(dropna=True)
    missing = located[column].isna().groupby(located["order_id"], sort=False).sum()
    unstable = distinct.gt(1) | (missing.gt(0) & distinct.gt(0))
    return set(unstable.loc[unstable].index)


def _insight(table: pd.DataFrame, overview: object) -> str:
    sentences = [
        "Duration is the number of calendar days from order date to ship date. It is not a delivery time."
    ]
    if not table.empty and {"ship_mode", "order_count"} <= set(table.columns):
        ranked = table.loc[table["ship_mode"].notna() & table["order_count"].notna()]
        if not ranked.empty:
            lead = ranked.sort_values(["order_count", "ship_mode"], ascending=[False, True], kind="mergesort").iloc[0]
            sentences.append(f"{lead['ship_mode']} has the most orders in this selection ({int(lead['order_count']):,}).")
    if getattr(overview, "average_order_duration_days", None) is not None:
        sentences.append("The average duration uses one duration per valid order, not an average of line durations.")
    return " ".join(sentences)


def _kpis(overview: object) -> tuple[KpiValue, ...]:
    lines = KpiValue("Total Order Lines", f"{overview.line_count:,}", True, "Each row is one order line.")
    orders = _count("Unique Orders", overview.order_count, _ORDERS_ABSENT, "Distinct order ids. Lines were not counted as orders.")
    valid = _count(
        "Orders with Valid Order-to-Shipment Duration",
        overview.valid_order_count,
        _ORDERS_ABSENT,
        "Orders whose lines share one order date and one ship date, with the ship date on or after the order date.",
    )
    average = _days(
        "Average Order-to-Shipment Duration",
        overview.average_order_duration_days,
        "One duration per valid order, in calendar days. This is not a delivery time. Line durations are not averaged.",
    )
    median = _days(
        "Median Order-to-Shipment Duration",
        overview.median_order_duration_days,
        "One duration per valid order, in calendar days. This is not a delivery time.",
    )
    same_day = _same_day(overview)
    missing_ship = _count(
        "Orders Missing Shipping Dates",
        overview.missing_ship_date_order_count,
        _ORDERS_ABSENT,
        "Orders with no ship date. Missing dates are not treated as zero days.",
    )
    invalid = _count(
        "Orders with Invalid Shipping Durations",
        overview.invalid_ship_date_order_count,
        _ORDERS_ABSENT,
        "Orders whose ship date is before the order date. Those durations are excluded.",
    )
    return (lines, orders, valid, average, median, same_day, missing_ship, invalid)


def _same_day(overview: object) -> KpiValue:
    share = overview.same_day_order_share
    if share is None:
        return KpiValue(
            "Same-Day Shipment Percentage",
            "Unavailable",
            False,
            "Same-day order share needs at least one order with a valid order-to-shipment duration.",
        )
    line_share = overview.same_day_line_share
    line_text = "unavailable" if line_share is None else f"{line_share:.1%}"
    return KpiValue(
        "Same-Day Shipment Percentage",
        f"{share:.1%}",
        True,
        f"Share of orders with a valid duration of zero calendar days. The line share is {line_text}.",
    )


def _notes(
    frame: pd.DataFrame,
    scoped: pd.DataFrame,
    start: date | None,
    end: date | None,
    ship_mode: str | None,
    region: str | None,
    filter_notes: tuple[str, ...],
    overview_note: str | None,
    threshold_days: int,
) -> tuple[str, ...]:
    notes = [_DURATION_NOTE, _CAUSE_NOTE, _THRESHOLD_NOTE]
    if start is not None and end is not None:
        notes.append(f"Order dates {start.strftime('%d %b %Y')} to {end.strftime('%d %b %Y')}.")
    if ship_mode:
        notes.append(f"Ship mode: {ship_mode}.")
    if region:
        notes.append(f"Region: {region}.")
    notes.extend(filter_notes)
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
    notes.append(
        f"Within threshold means {threshold_days} calendar days or fewer. Above threshold means a longer duration."
    )
    if overview_note:
        notes.append(overview_note)
    return tuple(dict.fromkeys(notes))


def _column(
    table: pd.DataFrame,
    label: str,
    measure: str,
    title: str,
    y_title: str,
    percent: bool = False,
) -> ChartSeries | None:
    if table.empty or label not in table.columns or measure not in table.columns:
        return None
    labels: list[str] = []
    values: list[float] = []
    for row in table.to_dict(orient="records"):
        value = row.get(measure)
        text = row.get(label)
        if value is None or pd.isna(value) or text is None or pd.isna(text):
            continue
        labels.append(str(int(text)) if label == "duration_days" else str(text))
        values.append(float(value))
    if not labels:
        return None
    if measure in {"sales", "profit"}:
        hover = tuple("" for _ in labels)
        rounding = " The hover is the sum of order-line amounts, rounded once to the nearest cent. Half a cent rounds up."
    else:
        hover = tuple("" for _ in labels)
        rounding = ""
    base_note = _DURATION_NOTE if "duration" in title.lower() else _CAUSE_NOTE if "mode" in title.lower() else None
    if measure == "profit_margin":
        base_note = f"{PROFIT_MARGIN_DEFINITION} {base_note or ''}".strip()
    note = None if base_note is None and not rounding else f"{base_note or ''}{rounding}".strip()
    return ChartSeries(
        title=title,
        kind="column",
        x=tuple(labels),
        y=tuple(values),
        x_title="Duration (calendar days)" if label == "duration_days" else "Group",
        y_title=y_title,
        color="#1F6FEB",
        hover=hover,
        note=note,
        y_format=(
            "percent"
            if percent
            else "currency"
            if measure in {"sales", "profit"}
            else "number"
        ),
    )


def _label_groups(table: pd.DataFrame) -> pd.DataFrame:
    if table.empty or "group" not in table.columns:
        return table.copy()
    labeled = table.copy()
    labeled["group"] = labeled["group"].map(lambda value: _GROUP_LABELS.get(str(value), str(value)))
    return labeled


def _overview_csv(overview: object) -> str:
    return pd.DataFrame(
        [
            {
                "line_count": overview.line_count,
                "order_count": overview.order_count,
                "valid_order_count": overview.valid_order_count,
                "average_order_duration_days": overview.average_order_duration_days,
                "median_order_duration_days": overview.median_order_duration_days,
                "same_day_order_share": overview.same_day_order_share,
                "same_day_line_share": overview.same_day_line_share,
                "missing_ship_date_order_count": overview.missing_ship_date_order_count,
                "missing_ship_date_line_count": overview.missing_ship_date_line_count,
                "invalid_ship_date_order_count": overview.invalid_ship_date_order_count,
                "invalid_ship_date_line_count": overview.invalid_ship_date_line_count,
                "missing_order_date_order_count": overview.missing_order_date_order_count,
                "missing_order_date_line_count": overview.missing_order_date_line_count,
                "inconsistent_order_count": overview.inconsistent_order_count,
                "unidentified_line_count": overview.unidentified_line_count,
            }
        ]
    ).to_csv(index=False)


def _count(label: str, value: int | None, absent: str, note: str) -> KpiValue:
    if value is None:
        return KpiValue(label, "Unavailable", False, absent)
    return KpiValue(label, f"{value:,}", True, note)


def _days(label: str, value: object, note: str) -> KpiValue:
    if value is None or pd.isna(value):
        return KpiValue(label, "Unavailable", False, "No order has one valid order-to-shipment duration.")
    number = float(value)
    text = f"{int(number)}" if number == int(number) else f"{number:,.2f}"
    return KpiValue(label, text, True, note)
