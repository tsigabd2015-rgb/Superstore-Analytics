"""Sales analytics for any canonical order-line table.

One row is one order line. Order counts use distinct ``order_id`` values, and
an order that spans periods is counted in the period of its earliest dated
line. Growth is the change from the previous calendar period, returned as a
ratio. Calendar-month seasonality pools the same month across years and is
separate from the chronological monthly series.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from src.analytics.aggregates import aggregate_by_order_date, grouped_profit_margin, summarise_lines
from src.analytics.capabilities import available_capability_names
from src.analytics.input import AnalyticsDataError, validate_analytics_frame

_TIME_PERIODS = {"day", "month", "quarter", "year"}
_GROWTH_PERIODS = {"month", "quarter", "year"}
_MONTH_NAMES = (
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
)
_PERIOD_COLUMNS = ["period", "sales", "line_count", "order_count", "incomplete"]
_GROWTH_COLUMNS = [
    "period",
    "sales",
    "previous_period",
    "previous_sales",
    "growth",
    "growth_note",
    "incomplete",
]


@dataclass(frozen=True)
class SalesOverview:
    """Headline sales figures. Unavailable order metrics are ``None``."""

    sales_total: float | None
    line_count: int
    order_count: int | None
    average_order_value: float | None
    average_daily_sales: float | None
    distinct_date_count: int
    sales_missing_count: int | None
    undated_line_count: int
    note: str | None


@dataclass(frozen=True)
class SalesExtremes:
    """Highest and lowest chronological sales periods."""

    highest_month: str | None
    highest_month_sales: float | None
    lowest_month: str | None
    lowest_month_sales: float | None
    highest_year: str | None
    highest_year_sales: float | None
    lowest_year: str | None
    lowest_year_sales: float | None
    note: str | None


def sales_overview(frame: pd.DataFrame) -> SalesOverview:
    """Return headline sales, order, and daily-rate figures.

    Average daily sales divides sales on dated lines by the number of distinct
    calendar dates. Undated lines stay in the sales total and out of that rate.
    Average order value comes from order totals, and it is ``None`` when
    ``order_id`` is absent.

    Args:
        frame: Canonical order lines. The object is not modified.

    Returns:
        Headline sales figures.

    Raises:
        AnalyticsDataError: ``order_date`` or ``sales`` is missing, or a
            present canonical column has the wrong type.
    """
    checked = _require_sales(frame)
    totals = summarise_lines(checked)
    dated = checked.loc[checked["order_date"].notna()]
    distinct_dates = int(dated["order_date"].dt.normalize().nunique()) if not dated.empty else 0
    observed_sales = dated["sales"].dropna()
    average_daily = None
    if distinct_dates and not observed_sales.empty:
        average_daily = float(observed_sales.sum()) / distinct_dates
    undated_lines = int(checked["order_date"].isna().sum())
    notes: list[str] = []
    if totals.order_count is None:
        notes.append("Unique orders and average order value need order_id.")
    if undated_lines:
        notes.append("Undated lines remain in total sales and are excluded from average daily sales.")
    return SalesOverview(
        sales_total=totals.sales_total,
        line_count=totals.line_count,
        order_count=totals.order_count,
        average_order_value=totals.average_order_value,
        average_daily_sales=average_daily,
        distinct_date_count=distinct_dates,
        sales_missing_count=totals.sales_missing_count,
        undated_line_count=undated_lines,
        note=" ".join(notes) or None,
    )


def daily_sales(frame: pd.DataFrame) -> pd.DataFrame:
    """Return sales, line counts, and order counts by calendar day."""
    return sales_by_period(frame, period="day")


def monthly_sales(frame: pd.DataFrame) -> pd.DataFrame:
    """Return chronological monthly sales, line counts, and order counts."""
    return sales_by_period(frame, period="month")


def quarterly_sales(frame: pd.DataFrame) -> pd.DataFrame:
    """Return chronological quarterly sales, line counts, and order counts."""
    return sales_by_period(frame, period="quarter")


def yearly_sales(frame: pd.DataFrame) -> pd.DataFrame:
    """Return chronological yearly sales, line counts, and order counts."""
    return sales_by_period(frame, period="year")


def sales_by_period(frame: pd.DataFrame, *, period: str) -> pd.DataFrame:
    """Return one row per day, month, quarter, or year.

    Sales stay on the line's own date. Each order is counted once, in the
    period of its earliest dated line. A period is incomplete when the dataset
    starts after that period's first day or ends before its last day. A single
    day is a complete period. Lines with no ``order_date`` stay in ``Undated``.

    Args:
        frame: Canonical order lines. The object is not modified.
        period: ``day``, ``month``, ``quarter``, or ``year``.

    Returns:
        Columns ``period``, ``sales``, ``line_count``, ``order_count``, and
        ``incomplete``. ``order_count`` is missing when ``order_id`` is absent.

    Raises:
        AnalyticsDataError: The period name is unknown, or the sales columns
            are unavailable.
    """
    checked = _require_sales(frame)
    if period not in _TIME_PERIODS:
        raise AnalyticsDataError(
            "Sales periods are day, month, quarter, or year.",
            code="invalid_period",
        )
    summary = aggregate_by_order_date(checked, period=period)
    first, last = _observed_bounds(checked)
    summary["incomplete"] = pd.array(
        [_is_incomplete(label, period, first, last) for label in summary["period"]],
        dtype="boolean",
    )
    ordered = _sort_periods(summary)
    return ordered.loc[:, _PERIOD_COLUMNS].reset_index(drop=True)


def month_over_month_growth(frame: pd.DataFrame) -> pd.DataFrame:
    """Return each month's growth against the previous calendar month."""
    return sales_growth(frame, period="month")


def quarter_over_quarter_growth(frame: pd.DataFrame) -> pd.DataFrame:
    """Return each quarter's growth against the previous calendar quarter."""
    return sales_growth(frame, period="quarter")


def year_over_year_growth(frame: pd.DataFrame) -> pd.DataFrame:
    """Return each year's growth against the previous calendar year."""
    return sales_growth(frame, period="year")


def sales_growth(frame: pd.DataFrame, *, period: str) -> pd.DataFrame:
    """Return growth against the previous comparable calendar period.

    Growth is ``(current - previous) / previous``. A missing previous period
    and a previous period whose sales are zero both leave growth empty. The
    result is a ratio: ``0.25`` means a 25 percent increase.

    Args:
        frame: Canonical order lines. The object is not modified.
        period: ``month``, ``quarter``, or ``year``.

    Returns:
        One row per observed chronological period, excluding ``Undated``.

    Raises:
        AnalyticsDataError: The period cannot be compared, or the sales
            columns are unavailable.
    """
    if period not in _GROWTH_PERIODS:
        raise AnalyticsDataError(
            "Growth periods are month, quarter, or year.",
            code="invalid_period",
        )
    observed = sales_by_period(frame, period=period)
    dated = observed.loc[observed["period"].ne("Undated")].copy()
    if dated.empty:
        return pd.DataFrame(columns=_GROWTH_COLUMNS)
    lookup = dict(zip(dated["period"], dated["sales"], strict=True))
    rows: list[dict[str, object]] = []
    for record in dated.itertuples(index=False):
        previous = _previous_period(str(record.period), period)
        if previous not in lookup or pd.isna(lookup[previous]):
            previous_sales: object = pd.NA
            growth: object = pd.NA
            note: object = "Previous period has no recorded sales."
        else:
            previous_sales = lookup[previous]
            growth, note = _growth_ratio(record.sales, previous_sales)
        rows.append(
            {
                "period": record.period,
                "sales": record.sales,
                "previous_period": previous,
                "previous_sales": previous_sales,
                "growth": growth,
                "growth_note": note,
                "incomplete": record.incomplete,
            }
        )
    return pd.DataFrame(rows).loc[:, _GROWTH_COLUMNS]


def sales_by_calendar_month(frame: pd.DataFrame) -> pd.DataFrame:
    """Return January-to-December sales pooled across the available years.

    This is seasonality, not the chronological monthly trend. A month with no
    lines is omitted. Average monthly sales is the mean of the years in which
    that month has a recorded sales total.

    Args:
        frame: Canonical order lines. The object is not modified.

    Returns:
        Calendar-month sales, line counts, order counts, year counts, and the
        average of the yearly monthly totals.
    """
    return _calendar_rollup(monthly_sales(frame), grain="month")


def sales_by_calendar_quarter(frame: pd.DataFrame) -> pd.DataFrame:
    """Return Q1-to-Q4 sales pooled across the available years.

    Args:
        frame: Canonical order lines. The object is not modified.

    Returns:
        Calendar-quarter sales, line counts, order counts, year counts, and
        the average of the yearly quarterly totals.
    """
    return _calendar_rollup(quarterly_sales(frame), grain="quarter")


@dataclass(frozen=True)
class SegmentSales:
    """Recorded customer-segment sales for one canonical table."""

    table: pd.DataFrame
    grouping: tuple[str, ...]
    note: str | None
    excluded_line_count: int


def sales_by_segment(frame: pd.DataFrame) -> SegmentSales:
    """Return sales, profit, margin, orders, and average order value by segment.

    The segment is the recorded ``segment`` value on the order line. It is not
    an RFM label. Lines with no segment are excluded and are not named. Sales
    stay on the line where they were recorded. An order that touches more than
    one segment is counted in each of those segments. Average order value is
    that segment's sales divided by the distinct orders counted there. Margin
    is total recorded profit divided by total sales, and it is omitted when
    profit is absent or segment sales are zero.

    Args:
        frame: Canonical order lines. The object is not modified.

    Returns:
        One row per recorded segment, sorted by sales.

    Raises:
        AnalyticsDataError: ``segment`` or ``sales`` is missing, or a present
            canonical column has the wrong type.
    """
    checked = validate_analytics_frame(frame)
    if "segment" not in checked.columns or "sales" not in checked.columns:
        raise AnalyticsDataError(
            "Segment sales analysis needs segment and sales.",
            code="missing_field",
        )
    named = checked.loc[checked["segment"].notna()].copy()
    excluded = int(checked["segment"].isna().sum())
    columns = ["segment", "line_count", "sales"]
    if "profit" in checked.columns:
        columns.extend(["profit", "profit_margin"])
    if "order_id" in checked.columns:
        columns.extend(["order_count", "average_order_value"])
    columns.append("sales_share")
    notes = [
        "Segments are the recorded segment on each order line. They are not RFM labels.",
        "An order that touches more than one segment is counted in each of those segments. Its sales stay on the line where they were recorded.",
        "Average order value is segment sales divided by the distinct orders counted in that segment.",
    ]
    if excluded == 1:
        notes.append("1 line has no segment and is excluded. It is not given a segment name.")
    elif excluded:
        notes.append(f"{excluded:,} lines have no segment and are excluded. They are not given a segment name.")
    totals = summarise_lines(checked)
    if totals.sales_total == 0:
        notes.append("Sales contribution is undefined because total sales are zero.")
    if named.empty:
        return SegmentSales(pd.DataFrame(columns=columns), ("segment",), " ".join(notes), excluded)
    grouped = named.groupby("segment", dropna=True, sort=False)
    table = grouped.size().rename("line_count").to_frame()
    table["sales"] = grouped["sales"].sum(min_count=1)
    if "profit" in checked.columns:
        table["profit"] = grouped["profit"].sum(min_count=1)
        table["profit_margin"] = grouped_profit_margin(named, ("segment",), table.index)
    if "order_id" in checked.columns:
        table["order_count"] = grouped["order_id"].nunique(dropna=True).astype("Int64")
        order_values: list[object] = []
        for sale, orders in zip(table["sales"], table["order_count"], strict=True):
            if pd.isna(sale) or pd.isna(orders) or int(orders) <= 0:
                order_values.append(pd.NA)
            else:
                order_values.append(float(sale) / int(orders))
        table["average_order_value"] = pd.Series(order_values, index=table.index, dtype="Float64")
    table = (
        table.reset_index()
        .sort_values(
            ["sales", "segment"],
            ascending=[False, True],
            na_position="last",
            kind="mergesort",
        )
        .reset_index(drop=True)
    )
    shares: list[object] = []
    for value in table["sales"]:
        if pd.isna(value) or totals.sales_total in (None, 0):
            shares.append(pd.NA)
        else:
            shares.append(float(value) / float(totals.sales_total))
    table["sales_share"] = pd.Series(shares, dtype="Float64")
    return SegmentSales(
        table.loc[:, columns].reset_index(drop=True),
        ("segment",),
        " ".join(notes),
        excluded,
    )


def extreme_sales_periods(frame: pd.DataFrame) -> SalesExtremes:
    """Return the highest and lowest chronological months and years.

    Periods with no recorded sales are left out. Ties resolve to the earliest
    period, and the note records that other periods share the total. One
    available period is both the highest and the lowest.

    Args:
        frame: Canonical order lines. The object is not modified.

    Returns:
        The extreme months and years, with a note when the comparison is thin.
    """
    months = _recorded(_dated(monthly_sales(frame)))
    years = _recorded(_dated(yearly_sales(frame)))
    high_month, high_month_sales, high_month_note = _extreme(months, highest=True, label="month")
    low_month, low_month_sales, low_month_note = _extreme(months, highest=False, label="month")
    high_year, high_year_sales, high_year_note = _extreme(years, highest=True, label="year")
    low_year, low_year_sales, low_year_note = _extreme(years, highest=False, label="year")
    notes = [
        note
        for note in (
            _thin_note(months, "month"),
            _thin_note(years, "year"),
            high_month_note,
            low_month_note,
            high_year_note,
            low_year_note,
        )
        if note
    ]
    return SalesExtremes(
        highest_month=high_month,
        highest_month_sales=high_month_sales,
        lowest_month=low_month,
        lowest_month_sales=low_month_sales,
        highest_year=high_year,
        highest_year_sales=high_year_sales,
        lowest_year=low_year,
        lowest_year_sales=low_year_sales,
        note=" ".join(notes) or None,
    )


def _require_sales(frame: pd.DataFrame) -> pd.DataFrame:
    checked = validate_analytics_frame(frame)
    if "sales" not in available_capability_names(checked):
        raise AnalyticsDataError(
            "Sales analytics needs order_date and sales.",
            code="missing_field",
        )
    return checked


def _observed_bounds(frame: pd.DataFrame) -> tuple[pd.Timestamp | None, pd.Timestamp | None]:
    observed = frame["order_date"].dropna()
    if observed.empty:
        return None, None
    return pd.Timestamp(observed.min()), pd.Timestamp(observed.max())


def _is_incomplete(
    label: object,
    period: str,
    first: pd.Timestamp | None,
    last: pd.Timestamp | None,
) -> object:
    if label == "Undated" or first is None or last is None or period == "day":
        return pd.NA if label == "Undated" else False
    span = _period_span(str(label), period)
    if span is None:
        return pd.NA
    start, end = span
    opening = start < first.normalize() <= end
    closing = start <= last.normalize() < end
    return bool(opening or closing)


def _period_span(label: str, period: str) -> tuple[pd.Timestamp, pd.Timestamp] | None:
    if period == "month":
        start = pd.Timestamp(f"{label}-01")
        end = start + pd.offsets.MonthEnd(0)
        return start, end.normalize()
    if period == "quarter":
        year = int(label[:4])
        quarter = int(label[-1])
        start_month = (quarter - 1) * 3 + 1
        start = pd.Timestamp(year=year, month=start_month, day=1)
        end = pd.Timestamp(year=year, month=start_month + 2, day=1) + pd.offsets.MonthEnd(0)
        return start, end.normalize()
    if period == "year":
        year = int(label)
        return pd.Timestamp(year=year, month=1, day=1), pd.Timestamp(year=year, month=12, day=31)
    return None


def _previous_period(label: str, period: str) -> str:
    if period == "month":
        previous = pd.Timestamp(f"{label}-01") - pd.DateOffset(months=1)
        return f"{previous.year:04d}-{previous.month:02d}"
    if period == "quarter":
        year = int(label[:4])
        quarter = int(label[-1])
        if quarter == 1:
            return f"{year - 1:04d}-Q4"
        return f"{year:04d}-Q{quarter - 1}"
    return f"{int(label) - 1:04d}"


def _growth_ratio(current: object, previous: object) -> tuple[object, object]:
    if pd.isna(current):
        return pd.NA, "Current period has no recorded sales."
    if pd.isna(previous):
        return pd.NA, "Previous period has no recorded sales."
    previous_value = float(previous)  # type: ignore[arg-type]
    if previous_value == 0:
        return pd.NA, "Previous period sales are zero, so growth is undefined."
    current_value = float(current)  # type: ignore[arg-type]
    return (current_value - previous_value) / previous_value, pd.NA


def _calendar_rollup(periods: pd.DataFrame, *, grain: str) -> pd.DataFrame:
    dated = _dated(periods)
    if grain == "month":
        key = "calendar_month"
        name = "month_name"
        average_name = "average_monthly_sales"
    else:
        key = "calendar_quarter"
        name = "quarter_name"
        average_name = "average_quarterly_sales"
    if dated.empty:
        return pd.DataFrame(
            columns=[key, name, "sales", "line_count", "order_count", "year_count", average_name]
        )
    if grain == "month":
        dated = dated.assign(calendar_month=dated["period"].str.slice(5, 7).astype(int))
    else:
        dated = dated.assign(calendar_quarter=dated["period"].str.slice(-1).astype(int))
    rows: list[dict[str, object]] = []
    for bucket, group in dated.groupby(key, sort=True):
        recorded = group["sales"].dropna()
        month_number = int(bucket)
        label = _MONTH_NAMES[month_number - 1] if grain == "month" else f"Q{month_number}"
        name_column = "month_name" if grain == "month" else "quarter_name"
        rows.append(
            {
                key: month_number,
                name_column: label,
                "sales": None if recorded.empty else float(recorded.sum()),
                "line_count": int(group["line_count"].sum()),
                "order_count": group["order_count"].sum(min_count=1),
                "year_count": int(group["period"].str.slice(0, 4).nunique()),
                average_name: None if recorded.empty else float(recorded.mean()),
            }
        )
    return pd.DataFrame(rows)


def _dated(periods: pd.DataFrame) -> pd.DataFrame:
    return periods.loc[periods["period"].ne("Undated")].copy()


def _recorded(periods: pd.DataFrame) -> pd.DataFrame:
    return periods.loc[periods["sales"].notna()].copy()


def _extreme(
    periods: pd.DataFrame,
    *,
    highest: bool,
    label: str,
) -> tuple[str | None, float | None, str | None]:
    if periods.empty:
        return None, None, None
    target = periods["sales"].max() if highest else periods["sales"].min()
    matches = periods.loc[periods["sales"].eq(target)].sort_values("period")
    chosen = matches.iloc[0]
    note = None
    if len(matches) > 1:
        direction = "highest" if highest else "lowest"
        note = f"{len(matches)} {label}s share the {direction} sales total."
    return str(chosen["period"]), float(chosen["sales"]), note


def _thin_note(periods: pd.DataFrame, label: str) -> str | None:
    if periods.empty:
        return f"No {label} has recorded sales."
    if len(periods) == 1:
        return f"Only one {label} has recorded sales."
    return None


def _sort_periods(frame: pd.DataFrame) -> pd.DataFrame:
    undated = frame["period"].eq("Undated")
    return pd.concat(
        [frame.loc[~undated].sort_values("period"), frame.loc[undated]],
        ignore_index=True,
    )
