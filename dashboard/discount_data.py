"""Discount analytics figures for one canonical order-line table.

The calculations come from the discount analytics engine. This module chooses
which of those results to show and does not replace their totals. It does not
import Streamlit or Plotly, and it does not rescale recorded discounts.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import pandas as pd

from dashboard.components.empty_selection import note_for_empty_selection
from dashboard.overview_data import ChartSeries, KpiValue, slice_by_order_date
from src.analytics.discounts import (
    DEFAULT_DISCOUNT_BANDS,
    DiscountBand,
    discount_band_for,
    discount_band_performance,
    discount_by_category,
    discount_by_customer_segment,
    discount_by_product,
    discount_by_region,
    discount_distribution,
    discount_overview,
    discount_profitability,
)
from src.analytics.aggregates import (
    AVERAGE_DISCOUNT_DEFINITION,
    PROFIT_MARGIN_DEFINITION,
    format_currency,
    missing_profit_notice,
    summarise_lines,
)
from src.analytics.explanations import DEFAULT_THRESHOLDS, EMPTY_EXPLANATION, Explanation, explain_discounts
from src.analytics.input import AnalyticsDataError

DISTRIBUTION_CHART_LIMIT = 12
_PROFIT_ABSENT = "Profit was not recorded. It is not calculated from cost."
_ORDERS_ABSENT = "Unique discounted orders need order_id. Lines were not counted as orders."
_SCALE_NOTE = (
    "Accepted discounts are finite and at least 0. "
    "Values are not rescaled, so a recorded 0.15 and a recorded 15 are different values. "
    "The default bands stop at 100%."
)
_CAUSAL_NOTE = "These figures describe the recorded lines. They do not show that a discount caused the profit."


class DiscountBandInputError(ValueError):
    """A custom discount-band definition cannot be used."""


@dataclass(frozen=True)
class DiscountModel:
    """KPIs, charts, tables, and CSV text for one filtered discount view."""

    kpis: tuple[KpiValue, ...]
    notes: tuple[str, ...]
    default_boundaries: str
    applied_boundaries: str
    omitted_bands: tuple[str, ...]
    distribution_table: pd.DataFrame
    distribution_note: str | None
    lines_by_discount: ChartSeries | None
    sales_by_discount: ChartSeries | None
    distribution_grouped: bool
    band_table: pd.DataFrame
    band_note: str | None
    sales_by_band: ChartSeries | None
    profit_by_band: ChartSeries | None
    margin_by_band: ChartSeries | None
    average_by_band: ChartSeries | None
    sales_contribution: ChartSeries | None
    profit_contribution: ChartSeries | None
    positive_table: pd.DataFrame
    negative_table: pd.DataFrame
    zero_table: pd.DataFrame
    profitability_note: str | None
    missing_line_count: int
    missing_sales: float | None
    invalid_line_count: int
    invalid_sales: float | None
    category_table: pd.DataFrame
    category_chart: ChartSeries | None
    category_note: str | None
    region_table: pd.DataFrame
    region_sales: ChartSeries | None
    region_discount: ChartSeries | None
    region_note: str | None
    segment_table: pd.DataFrame
    segment_sales: ChartSeries | None
    segment_discount: ChartSeries | None
    segment_note: str | None
    overview_csv: str
    distribution_csv: str
    band_csv: str
    category_csv: str
    region_csv: str
    segment_csv: str
    insight: str | None = None
    explanation: Explanation = EMPTY_EXPLANATION
    segment_margin: ChartSeries | None = None
    segment_discounted_sales: ChartSeries | None = None
    product_table: pd.DataFrame | None = None
    product_chart: ChartSeries | None = None
    product_note: str | None = None
    product_highlights: tuple[str, ...] = ()
    product_csv: str = ""


def default_band_text() -> str:
    """Return the default bands as editable lines of name, lower, upper."""
    lines: list[str] = []
    for band in DEFAULT_DISCOUNT_BANDS:
        upper = "" if band.upper is None else f"{band.upper:g}"
        lines.append(f"{band.name}, {band.lower:g}, {upper}")
    return "\n".join(lines)


def parse_discount_bands(text: str) -> tuple[DiscountBand, ...]:
    """Parse and validate custom bands without changing recorded discounts.

    Each non-blank line is ``name, lower, upper``. A blank upper bound means
    the band has no maximum.

    Raises:
        DiscountBandInputError: The text is incomplete or the engine rejects it.
    """
    bands: list[DiscountBand] = []
    for line_number, raw in enumerate(text.splitlines(), start=1):
        if not raw.strip():
            continue
        parts = [part.strip() for part in raw.split(",")]
        if len(parts) < 3 or not parts[0]:
            raise DiscountBandInputError(
                f"Line {line_number} needs a name, a lower bound, and an upper bound. "
                "Leave the upper bound blank when the band has no maximum."
            )
        try:
            lower = float(parts[1])
            upper = None if parts[2] == "" else float(parts[2])
        except ValueError as exc:
            raise DiscountBandInputError("Discount band boundaries must be numeric.") from exc
        bands.append(DiscountBand(parts[0], lower, upper))
    if not bands:
        raise DiscountBandInputError("Discount bands must contain at least one interval.")
    parsed = tuple(bands)
    try:
        discount_band_for(0.0, parsed)
    except AnalyticsDataError as exc:
        raise DiscountBandInputError(str(exc)) from exc
    return parsed


def describe_bands(bands: tuple[DiscountBand, ...]) -> str:
    """Return a readable list of band boundaries."""
    return "; ".join(_boundary(band) for band in bands)


def choice_values(frame: pd.DataFrame, column: str, start: date | None, end: date | None) -> tuple[str, ...]:
    """Return recorded values of one column inside the selected dates."""
    scoped = slice_by_order_date(frame, start, end) if start is not None and end is not None else frame
    if column not in scoped.columns:
        return ()
    return tuple(sorted({str(value) for value in scoped[column].dropna().unique()}))


def discount_cache_key(
    dataset_id: str,
    start: date | None,
    end: date | None,
    category: str | None,
    region: str | None,
    bands: tuple[DiscountBand, ...],
) -> str:
    """Return the cache key for one dataset, filter, and band definition."""
    start_text = "all" if start is None else start.isoformat()
    end_text = "all" if end is None else end.isoformat()
    band_text = ";".join(
        f"{band.name}:{band.lower:g}:{'' if band.upper is None else format(band.upper, 'g')}" for band in bands
    )
    return f"discounts|{dataset_id}|{start_text}|{end_text}|{category or ''}|{region or ''}|{band_text}"


def load_discounts(
    cache: dict[str, object],
    dataset_id: str,
    frame: pd.DataFrame,
    start: date | None,
    end: date | None,
    category: str | None,
    region: str | None,
    bands: tuple[DiscountBand, ...],
) -> DiscountModel:
    """Return a cached discount view, building it when the key is new."""
    key = discount_cache_key(dataset_id, start, end, category, region, bands)
    found = cache.get(key)
    if isinstance(found, DiscountModel):
        return found
    model = build_discounts(frame, start, end, category, region, bands)
    cache[key] = model
    return model


def build_discounts(
    frame: pd.DataFrame,
    start: date | None,
    end: date | None,
    category: str | None = None,
    region: str | None = None,
    bands: tuple[DiscountBand, ...] = DEFAULT_DISCOUNT_BANDS,
) -> DiscountModel:
    """Build the discount page for the selected filters and bands.

    Args:
        frame: Canonical order lines. The object is not modified.
        start: First order date to include, or ``None`` when dates are not filtered.
        end: Last order date to include.
        category: One recorded category, or ``None`` for every category.
        region: One recorded region, or ``None`` for every region.
        bands: Band definitions. The default argument is the engine's default bands.

    Returns:
        KPI cards, charts, tables, and CSV text.
    """
    scoped = _scope(frame, start, end, category, region)
    has_profit = "profit" in scoped.columns
    overview = discount_overview(scoped)
    distribution = discount_distribution(scoped)
    band_result = discount_band_performance(scoped, bands)
    profitability = discount_profitability(scoped, bands) if has_profit else None
    categories = discount_by_category(scoped, bands)
    regions = discount_by_region(scoped, bands)
    segments = discount_by_customer_segment(scoped, bands)
    products = discount_by_product(scoped, bands)
    product_table, product_highlights, product_note = _product_view(
        products.table,
        products.note,
        overview.profit_margin,
    )
    grouped = len(distribution.table) > DISTRIBUTION_CHART_LIMIT
    chart_source = band_result.table if grouped else distribution.table
    chart_label = "discount_band" if grouped else "discount"
    positive = profitability.positive_bands if profitability is not None else _empty()
    negative = profitability.negative_bands if profitability is not None else _empty()
    zero = _zero_profit(profitability.bands) if profitability is not None else _empty()
    present = set() if band_result.table.empty else set(band_result.table["discount_band"].astype(str))
    omitted = tuple(band.name for band in bands if band.name not in present)
    return DiscountModel(
        kpis=_kpis(overview, has_profit),
        notes=_notes(frame, scoped, start, end, category, region, overview.note, grouped, omitted),
        default_boundaries=describe_bands(DEFAULT_DISCOUNT_BANDS),
        applied_boundaries=describe_bands(bands),
        omitted_bands=omitted,
        distribution_table=distribution.table,
        distribution_note=distribution.note,
        lines_by_discount=_column(chart_source, chart_label, "line_count", "Lines by recorded discount" if not grouped else "Lines by discount band", "Lines", False),
        sales_by_discount=_column(chart_source, chart_label, "sales", "Sales by recorded discount" if not grouped else "Sales by discount band", "Sales", False),
        distribution_grouped=grouped,
        band_table=band_result.table,
        band_note=band_result.note,
        sales_by_band=_column(band_result.table, "discount_band", "sales", "Sales by band", "Sales", False),
        profit_by_band=_column(band_result.table, "discount_band", "profit", "Profit by band", "Profit", False),
        margin_by_band=_column(band_result.table, "discount_band", "profit_margin", "Profit margin by band", "Profit margin", True),
        average_by_band=_column(band_result.table, "discount_band", "average_discount", "Average discount by band", "Average discount", False),
        sales_contribution=_column(band_result.table, "discount_band", "sales_share", "Sales contribution by band", "Sales contribution", True),
        profit_contribution=_column(band_result.table, "discount_band", "profit_share", "Profit contribution by band", "Profit contribution", True),
        positive_table=positive,
        negative_table=negative,
        zero_table=zero,
        profitability_note=None if profitability is None else profitability.note,
        missing_line_count=band_result.missing_line_count,
        missing_sales=band_result.missing_sales,
        invalid_line_count=band_result.invalid_line_count,
        invalid_sales=band_result.invalid_sales,
        category_table=categories.table,
        category_chart=_column(categories.table, ("category", "discount_band"), "sales", "Sales by category and discount band", "Sales", False),
        category_note=categories.note,
        region_table=regions.table,
        region_sales=_column(regions.table, "region", "sales", "Sales by region", "Sales", False),
        region_discount=_column(regions.table, "region", "average_discount", "Average discount by region", "Average discount", False),
        region_note=regions.note,
        segment_table=segments.table,
        segment_sales=_column(segments.table, "segment", "sales", "Sales by customer segment", "Sales", False),
        segment_discount=_column(segments.table, "segment", "average_discount", "Average discount by customer segment", "Average discount", False),
        segment_margin=_column(segments.table, "segment", "profit_margin", "Profit margin by customer segment", "Profit margin", True),
        segment_discounted_sales=_column(
            segments.table,
            "segment",
            "discounted_sales_share",
            "Discounted sales contribution by segment",
            "Discounted sales contribution",
            True,
        ),
        segment_note=_segment_note(segments.note),
        product_table=product_table,
        product_chart=_column(
            product_table.head(10),
            _product_axis(product_table),
            "average_discount",
            "Highest average discounts by product",
            "Average discount",
            False,
        ),
        product_note=product_note,
        product_highlights=product_highlights,
        product_csv=product_table.to_csv(index=False),
        overview_csv=_overview_csv(overview),
        distribution_csv=distribution.table.to_csv(index=False),
        band_csv=band_result.table.to_csv(index=False),
        category_csv=categories.table.to_csv(index=False),
        region_csv=regions.table.to_csv(index=False),
        segment_csv=segments.table.to_csv(index=False),
        insight=_insight(positive, negative),
        explanation=explain_discounts(scoped, bands),
    )


def _scope(
    frame: pd.DataFrame,
    start: date | None,
    end: date | None,
    category: str | None,
    region: str | None,
) -> pd.DataFrame:
    scoped = slice_by_order_date(frame, start, end) if start is not None and end is not None else frame.copy()
    if category and "category" in scoped.columns:
        scoped = scoped.loc[scoped["category"].astype("string").eq(category)].copy()
    if region and "region" in scoped.columns:
        scoped = scoped.loc[scoped["region"].astype("string").eq(region)].copy()
    return scoped


def _kpis(overview: object, has_profit: bool) -> tuple[KpiValue, ...]:
    sales = _money("Total Sales", overview.sales_total, "Sales on every line in the selected filters.")
    if has_profit:
        profit = _money("Total Profit", overview.profit_total, None)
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
        profit = KpiValue("Total Profit", "Unavailable", False, _PROFIT_ABSENT)
        margin = KpiValue("Overall Profit Margin", "Unavailable", False, _PROFIT_ABSENT)
    average = _discount_kpi("Average Discount", overview.average_discount, AVERAGE_DISCOUNT_DEFINITION)
    median = _discount_kpi("Median Discount", overview.median_discount, "Accepted discounts only, including explicit zeros. Missing discounts are excluded.")
    share = overview.discounted_line_share
    percent = (
        KpiValue("Percentage of Lines Discounted", "Unavailable", False, "No order lines are in the selected filters.")
        if share is None
        else KpiValue("Percentage of Lines Discounted", f"{share:.1%}", True, "Lines whose accepted discount is greater than zero.")
    )
    orders = (
        KpiValue("Unique Orders with Discounts", "Unavailable", False, _ORDERS_ABSENT)
        if overview.discounted_order_count is None
        else KpiValue("Unique Orders with Discounts", f"{overview.discounted_order_count:,}", True, "Orders with at least one accepted discount above zero.")
    )
    return (
        sales,
        profit,
        margin,
        average,
        median,
        KpiValue("Discounted Lines", f"{overview.discounted_line_count:,}", True, "Lines whose accepted discount is greater than zero."),
        percent,
        orders,
        KpiValue("Missing Discounts", f"{overview.missing_discount_count:,}", True, "Missing discounts are excluded from averages and are not treated as zero."),
        KpiValue("Invalid Discounts", f"{overview.invalid_discount_count:,}", True, "Negative and non-finite discounts are invalid and are not treated as zero."),
        KpiValue("Zero-Discount Lines", f"{overview.zero_discount_line_count:,}", True, "Lines whose recorded discount is exactly zero."),
    )


def _notes(
    frame: pd.DataFrame,
    scoped: pd.DataFrame,
    start: date | None,
    end: date | None,
    category: str | None,
    region: str | None,
    overview_note: str | None,
    grouped: bool,
    omitted: tuple[str, ...],
) -> tuple[str, ...]:
    notes = [_SCALE_NOTE, _CAUSAL_NOTE]
    if start is not None and end is not None:
        notes.append(f"Order dates {start.strftime('%d %b %Y')} to {end.strftime('%d %b %Y')}.")
        if "order_date" in frame.columns:
            undated = int(frame["order_date"].isna().sum())
            if undated:
                notes.append(f"{undated} lines have no order date and are outside the date range.")
    if category:
        notes.append(f"Category: {category}.")
    if region:
        notes.append(f"Region: {region}.")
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
    if grouped:
        notes.append(
            "The discount-value chart groups accepted discounts into the configured bands because many values are recorded. "
            "The table and download keep each recorded discount value."
        )
    if omitted:
        notes.append(
            "Configured bands with no accepted discounts are omitted from the tables: " + ", ".join(omitted) + "."
        )
    if overview_note:
        notes.append(overview_note)
    return tuple(dict.fromkeys(notes))


def _column(
    table: pd.DataFrame,
    label: str | tuple[str, ...],
    measure: str,
    title: str,
    y_title: str,
    percent: bool,
) -> ChartSeries | None:
    if table.empty or measure not in table.columns:
        return None
    rows = table.to_dict(orient="records")
    if label == "discount":
        rows = sorted(rows, key=lambda row: float(row["discount"]))
    labels: list[str] = []
    values: list[float] = []
    for row in rows:
        value = row.get(measure)
        text = _label(row, label)
        if value is None or pd.isna(value) or text is None:
            continue
        labels.append(text)
        values.append(float(value))
    if not labels:
        return None
    return ChartSeries(
        title=title,
        kind="column",
        x=tuple(labels),
        y=tuple(values),
        x_title="Discount",
        y_title=y_title,
        color="#1F6FEB",
        hover=tuple("" for _ in labels),
        note=(
            _SCALE_NOTE
            if measure in {"average_discount", "median_discount"}
            else PROFIT_MARGIN_DEFINITION
            if measure == "profit_margin"
            else "Profit contribution is group profit divided by selected profit. It is shown only when selected profit is positive."
            if measure == "profit_share"
            else None
        ),
        y_format=(
            "percent"
            if percent
            else "currency"
            if measure in {"sales", "profit"}
            else "number"
        ),
    )


def _label(row: dict[str, object], label: str | tuple[str, ...]) -> str | None:
    if isinstance(label, tuple):
        parts: list[str] = []
        for key in label:
            value = row.get(key)
            if value is None or pd.isna(value):
                return None
            parts.append(_discount_text(value) if key == "discount" else str(value))
        return " · ".join(parts)
    value = row.get(label)
    if value is None or pd.isna(value):
        return None
    if label == "discount":
        return _discount_text(value)
    return str(value)


def _zero_profit(table: pd.DataFrame) -> pd.DataFrame:
    if table.empty or "profit" not in table.columns:
        return _empty()
    return table.loc[table["profit"].notna() & table["profit"].eq(0)].reset_index(drop=True)


def _overview_csv(overview: object) -> str:
    return pd.DataFrame(
        [
            {
                "sales_total": overview.sales_total,
                "profit_total": overview.profit_total,
                "profit_margin": overview.profit_margin,
                "average_discount": overview.average_discount,
                "median_discount": overview.median_discount,
                "discounted_line_count": overview.discounted_line_count,
                "discounted_line_share": overview.discounted_line_share,
                "discounted_order_count": overview.discounted_order_count,
                "line_count": overview.line_count,
                "zero_discount_line_count": overview.zero_discount_line_count,
                "missing_discount_count": overview.missing_discount_count,
                "invalid_discount_count": overview.invalid_discount_count,
            }
        ]
    ).to_csv(index=False)


def _insight(positive: pd.DataFrame, negative: pd.DataFrame) -> str:
    def names(table: pd.DataFrame) -> list[str]:
        if table.empty or "discount_band" not in table.columns:
            return []
        return [str(value) for value in table["discount_band"].dropna()]

    parts: list[str] = []
    profitable = names(positive)
    loss_making = names(negative)
    if profitable:
        parts.append(f"{', '.join(profitable)} have positive total profit in this selection.")
    if loss_making:
        parts.append(f"{', '.join(loss_making)} have negative total profit in this selection.")
    parts.append("These figures describe the recorded lines. They do not show that a discount caused the profit.")
    return " ".join(parts)


def _money(label: str, value: object, note: str | None) -> KpiValue:
    if value is None or pd.isna(value):
        return KpiValue(label, "Unavailable", False, note or "This sales total was not recorded.")
    return KpiValue(label, format_currency(float(value)), True, note)


def _discount_kpi(label: str, value: object, note: str) -> KpiValue:
    if value is None or pd.isna(value):
        return KpiValue(label, "Unavailable", False, "No accepted discount is recorded in the selected filters.")
    return KpiValue(label, _discount_text(value), True, note)


def _discount_text(value: object) -> str:
    text = f"{float(value):.6f}".rstrip("0").rstrip(".")  # type: ignore[arg-type]
    return "0" if text in {"", "-0"} else text


def _boundary(band: DiscountBand) -> str:
    if band.upper is not None and band.lower == band.upper:
        return f"{band.name}: exactly {band.lower:g}"
    if band.upper is None:
        return f"{band.name}: greater than {band.lower:g}"
    return f"{band.name}: greater than {band.lower:g} and at most {band.upper:g}"


def _segment_note(engine_note: str | None) -> str:
    definition = (
        f"{AVERAGE_DISCOUNT_DEFINITION} "
        "The mean is calculated on order lines, not on customers or orders. "
        "Missing and invalid discounts are excluded and are not treated as zero. "
        "Discounted sales contribution is sales on lines with an accepted discount above zero, divided by selected sales. "
        "It is omitted when selected sales are zero. "
        "An order is counted in a segment only when every included line shares that segment. "
        f"{PROFIT_MARGIN_DEFINITION} {_CAUSAL_NOTE}"
    )
    if engine_note:
        return f"{engine_note} {definition}"
    return definition


def _product_view(
    table: pd.DataFrame,
    engine_note: str | None,
    selection_margin: float | None,
) -> tuple[pd.DataFrame, tuple[str, ...], str]:
    minimum = DEFAULT_THRESHOLDS.min_group_lines
    note = (
        f"Products with fewer than {minimum} order lines are omitted from this table and chart. "
        f"{AVERAGE_DISCOUNT_DEFINITION} "
        "Quantity is the sum of recorded line quantity. "
        f"{PROFIT_MARGIN_DEFINITION} "
        "A margin is omitted when product sales are zero or profit was not recorded. "
        f"{_CAUSAL_NOTE}"
    )
    if engine_note:
        note = f"{engine_note} {note}"
    if table.empty or "line_count" not in table.columns:
        return table, (), note
    eligible = table.loc[table["line_count"].ge(minimum)].copy()
    if "average_discount" in eligible.columns:
        eligible = eligible.sort_values(
            ["average_discount", "sales"],
            ascending=[False, False],
            na_position="last",
            kind="mergesort",
        )
    eligible = eligible.reset_index(drop=True)
    highlights: list[str] = []
    ranked = eligible.loc[eligible["average_discount"].notna()] if "average_discount" in eligible.columns else eligible.iloc[0:0]
    if not ranked.empty:
        top = ranked.iloc[0]
        highlights.append(
            f"{_product_name(top)} has the highest average recorded discount in this table at {float(top.average_discount):.3f}."
        )
    if "profit" in eligible.columns:
        losses = eligible.loc[eligible["profit"].lt(0)]
        if not losses.empty:
            names = ", ".join(_product_name(row) for row in losses.head(3).itertuples(index=False))
            highlights.append(
                f"{len(losses)} product{'s' if len(losses) != 1 else ''} in this table "
                f"{'have' if len(losses) != 1 else 'has'} negative recorded profit. Examples: {names}."
            )
    if selection_margin is not None and {"profit_margin", "sales"}.issubset(eligible.columns):
        defined = eligible.loc[eligible["profit_margin"].notna() & eligible["sales"].gt(0)]
        weak = defined.loc[defined["profit_margin"].le(selection_margin - DEFAULT_THRESHOLDS.margin_gap)]
        if not weak.empty:
            chosen = weak.sort_values(["sales", "profit_margin"], ascending=[False, True], kind="mergesort").iloc[0]
            highlights.append(
                f"{_product_name(chosen)} has {format_currency(float(chosen.sales))} of sales and a recorded margin of "
                f"{float(chosen.profit_margin):.1%}, at least {DEFAULT_THRESHOLDS.margin_gap:.0%} below the selection margin of {selection_margin:.1%}."
            )
    omitted = int(table["line_count"].lt(minimum).sum())
    if omitted:
        note += f" {omitted} product{'s' if omitted != 1 else ''} omitted for having fewer than {minimum} lines."
    return eligible, tuple(highlights), note


def _product_axis(table: pd.DataFrame) -> str:
    if "product_id" in table.columns:
        return "product_id"
    return "product_name"


def _product_name(row: object) -> str:
    conflict = bool(getattr(row, "name_conflict", False))
    name = getattr(row, "product_name", None)
    identity = getattr(row, "product_id", None)
    if name is not None and not pd.isna(name) and not conflict:
        if identity is None or pd.isna(identity) or str(identity) == str(name):
            return str(name)
        return f"{name} ({identity})"
    if identity is not None and not pd.isna(identity):
        return str(identity)
    return str(name)


def _empty() -> pd.DataFrame:
    return pd.DataFrame()
