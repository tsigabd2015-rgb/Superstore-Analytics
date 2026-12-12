"""Shared totals for canonical order-line tables.

One row is one order line. Order counts use distinct ``order_id`` values.
Profit margin uses only lines that have both recorded profit and recorded
sales. Missing profit is not treated as zero, and a recorded zero stays zero.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal

import pandas as pd

from src.analytics.input import AnalyticsDataError, validate_analytics_frame

PROFIT_MARGIN_DEFINITION = (
    "Profit margin = Recorded profit divided by sales on the same lines. "
    "Lines with no recorded profit stay out of both figures and are not treated as zero profit. "
    "A recorded profit of zero remains in the margin. "
    "Total sales can include lines whose profit is missing. Recorded profit does not, "
    "so the margin can cover fewer lines than total sales."
)
AVERAGE_ORDER_VALUE_DEFINITION = "Average order value = Total sales / Distinct orders."
AVERAGE_DISCOUNT_DEFINITION = (
    "Average discount = Unweighted arithmetic mean of the recorded discount values, "
    "including zero-discount lines. "
    "The average is shown on the original recorded scale. "
    "A recorded 0.15 stays 0.15, and a recorded 15 stays 15. "
    "Values are not multiplied by 100."
)

_PERIODS = {"day", "month", "quarter", "year"}


@dataclass(frozen=True)
class LineTotals:
    """Totals across order lines. Unavailable measures are ``None``."""

    line_count: int
    sales_total: float | None
    sales_missing_count: int | None
    profit_total: float | None
    profit_missing_count: int | None
    profit_recorded_count: int | None
    profit_missing_share: float | None
    profit_margin: float | None
    order_count: int | None
    customer_count: int | None
    average_order_value: float | None
    margin_note: str | None


def summarise_lines(frame: pd.DataFrame) -> LineTotals:
    """Summarise a canonical line table without changing it.

    Args:
        frame: Canonical order lines.

    Returns:
        Line counts and the totals that the available columns support.
    """
    checked = validate_analytics_frame(frame)
    sales_total, sales_missing = _total(checked, "sales")
    profit_total, _ = _total(checked, "profit")
    profit_recorded, profit_missing, profit_share = _profit_coverage(checked)
    margin, margin_note = paired_profit_margin(checked)
    order_count = _unique_count(checked, "order_id")
    identified_sales = _identified_sales(checked)
    average_order_value = None
    if order_count and identified_sales is not None:
        average_order_value = identified_sales / order_count
    return LineTotals(
        line_count=len(checked),
        sales_total=sales_total,
        sales_missing_count=sales_missing,
        profit_total=profit_total,
        profit_missing_count=profit_missing,
        profit_recorded_count=profit_recorded,
        profit_missing_share=profit_share,
        profit_margin=margin,
        order_count=order_count,
        customer_count=_unique_count(checked, "customer_id"),
        average_order_value=average_order_value,
        margin_note=margin_note,
    )


def profit_contribution_share(profit: object, profit_total: float | None) -> object:
    """Return one group's profit divided by selected profit.

    The share is available only when selected profit is positive. It is
    unavailable when selected profit is missing, zero, or negative. A missing
    group profit stays missing and is not treated as zero.
    """
    if profit_total is None or profit_total <= 0 or profit is None or pd.isna(profit):
        return pd.NA
    return float(profit) / float(profit_total)


def profit_contribution_note(profit_total: float | None) -> str | None:
    """Explain why profit contribution is withheld.

    A positive total needs no note. Zero keeps the existing wording. A
    negative total is withheld for the same reason: the ratio is not a share
    of profit.
    """
    if profit_total == 0:
        return "Profit contribution is undefined because total profit is zero."
    if profit_total is not None and profit_total < 0:
        return "Profit contribution is unavailable because total profit is negative."
    return None


def missing_profit_notice(
    count: int | None,
    recorded: int | None = None,
    lines: int | None = None,
) -> str | None:
    """Describe lines whose profit was missing or not a finite number.

    A count of zero or a missing profit column returns ``None``. A recorded
    profit of zero is not included in the count. ``lines`` adds the coverage
    share when the table has rows.
    """
    if count is None or count <= 0:
        return None
    if count == 1:
        opening = "1 order line has no recorded profit"
        stay = "That line stays"
        possessive = "Its"
        sales_word = "its"
    else:
        opening = f"{count:,} order lines have no recorded profit"
        stay = "Those lines stay"
        possessive = "Their"
        sales_word = "their"
    if lines:
        opening += f", {count / lines:.1%} of {lines:,} order lines"
    recorded_clause = ""
    if recorded is not None:
        noun = "order line has" if recorded == 1 else "order lines have"
        recorded_clause = f" {recorded:,} {noun} recorded profit, including a profit of zero."
    return (
        f"{opening}.{recorded_clause} "
        f"{stay} in sales and order counts. "
        f"{possessive} profit is not treated as zero, and {sales_word} sales are left out of the profit margin."
    )


def paired_profit_margin(frame: pd.DataFrame) -> tuple[float | None, str | None]:
    """Return profit divided by sales for lines that have both values.

    Lines with missing profit or missing sales are left out of both the
    numerator and the denominator. They are not removed from the table.
    """
    if "profit" not in frame.columns or "sales" not in frame.columns:
        return None, "Aggregate margin needs both profit and sales."
    paired = frame["profit"].notna() & frame["sales"].notna()
    if not bool(paired.any()):
        return None, "Aggregate margin needs both profit and sales."
    paired_sales = float(frame.loc[paired, "sales"].sum())
    if paired_sales == 0:
        return None, "Aggregate margin is undefined because total sales are zero."
    return float(frame.loc[paired, "profit"].sum()) / paired_sales, None


def grouped_profit_margin(frame: pd.DataFrame, keys: tuple[str, ...], index: pd.Index) -> pd.Series:
    """Return one paired margin for each group already aggregated in ``index``.

    Group sales and profit totals are not used. Only lines inside the group
    with both recorded profit and recorded sales enter that group's margin.
    """
    result = pd.Series(pd.NA, index=index, dtype="Float64")
    if frame.empty or not keys or "profit" not in frame.columns or "sales" not in frame.columns:
        return result
    paired = frame.loc[frame["profit"].notna() & frame["sales"].notna()]
    if paired.empty:
        return result
    grouped = paired.groupby(list(keys), dropna=False, sort=False)
    sales = grouped["sales"].sum()
    profit = grouped["profit"].sum()
    margin = profit.div(sales).where(sales.ne(0))
    aligned = margin.reindex(index)
    return pd.Series(aligned.to_numpy(), index=index, dtype="Float64")


def profit_margin(profit_total: float | None, sales_total: float | None) -> tuple[float | None, str | None]:
    """Return total profit divided by total sales.

    Args:
        profit_total: Sum of recorded profit, or ``None`` when profit is absent.
        sales_total: Sum of recorded sales, or ``None`` when sales is absent.

    Returns:
        The aggregate margin and a note when it cannot be calculated.
        Line-level ratios are not averaged.
    """
    if profit_total is None or sales_total is None:
        return None, "Aggregate margin needs both profit and sales."
    if sales_total == 0:
        return None, "Aggregate margin is undefined because total sales are zero."
    return profit_total / sales_total, None


def format_currency(value: object) -> str:
    """Format one summed amount in dollars.

    The amount is rounded once to the nearest cent. Half a cent rounds away
    from zero. Lines are not rounded before they are added.
    """
    amount = Decimal(str(value))
    cents = amount.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    formatted = f"{abs(cents):,.2f}"
    if cents < 0:
        return f"-${formatted}"
    return f"${formatted}"


def aggregate_orders(frame: pd.DataFrame) -> pd.DataFrame:
    """Return one row per order by summing its lines.

    Args:
        frame: Canonical order lines. The object is not modified.

    Returns:
        A new table with one row for each non-null ``order_id``.

    Raises:
        AnalyticsDataError: ``order_id`` is not present. Lines are not treated
            as orders.
    """
    checked = validate_analytics_frame(frame)
    if "order_id" not in checked.columns:
        raise AnalyticsDataError(
            "Order metrics need order_id. A line was not counted as an order.",
            code="missing_field",
        )
    identified = checked.loc[checked["order_id"].notna()].copy()
    if identified.empty:
        return _empty_orders(checked)
    grouped = identified.groupby("order_id", sort=False)
    orders = pd.DataFrame({"line_count": grouped.size()})
    if "sales" in identified.columns:
        orders["sales"] = grouped["sales"].sum(min_count=1)
    if "profit" in identified.columns:
        orders["profit"] = grouped["profit"].sum(min_count=1)
    if "order_date" in identified.columns:
        orders["order_date"] = grouped["order_date"].min()
    if "customer_id" in identified.columns:
        orders["customer_id"] = grouped["customer_id"].agg(_single_value)
    return orders.reset_index()


def aggregate_by_order_date(frame: pd.DataFrame, *, period: str = "month") -> pd.DataFrame:
    """Summarise lines by the period of ``order_date``.

    Sales stay on the line date. An order is counted once, in the period of
    its earliest dated line, so the same order is not counted in two periods.
    Lines with no ``order_date`` remain in an ``Undated`` period.

    Args:
        frame: Canonical order lines. The object is not modified.
        period: ``day``, ``month``, ``quarter``, or ``year``.

    Returns:
        A new table with one row per period.

    Raises:
        AnalyticsDataError: ``order_date`` is missing or ``period`` is unknown.
    """
    checked = validate_analytics_frame(frame)
    if period not in _PERIODS:
        raise AnalyticsDataError(
            "Date aggregation accepts day, month, quarter, or year.",
            code="invalid_period",
        )
    if "order_date" not in checked.columns:
        raise AnalyticsDataError(
            "Date aggregation needs order_date.",
            code="missing_field",
        )
    working = checked.copy()
    working["_period"] = working["order_date"].map(lambda value: _period_label(value, period))
    grouped = working.groupby("_period", sort=False, dropna=False)
    summary = pd.DataFrame({"line_count": grouped.size()})
    if "sales" in working.columns:
        summary["sales"] = grouped["sales"].sum(min_count=1)
    if "profit" in working.columns:
        summary["profit"] = grouped["profit"].sum(min_count=1)
    summary["order_count"] = _order_counts(working, period).reindex(summary.index)
    summary.index.name = "period"
    return summary.reset_index()


def _profit_coverage(frame: pd.DataFrame) -> tuple[int | None, int | None, float | None]:
    """Return recorded lines, incomplete lines, and the incomplete share.

    Incomplete profit is missing or non-finite. A recorded zero is recorded.
    The share is unavailable when profit is absent or the table has no lines.
    """
    if "profit" not in frame.columns:
        return None, None, None
    recorded = int(frame["profit"].notna().sum())
    missing = len(frame) - recorded
    share = missing / len(frame) if len(frame) else None
    return recorded, missing, share


def _total(frame: pd.DataFrame, column: str) -> tuple[float | None, int | None]:
    if column not in frame.columns:
        return None, None
    values = frame[column]
    missing = int(values.isna().sum())
    if not values.notna().any():
        return None, missing
    return float(values.sum(min_count=1)), missing


def _unique_count(frame: pd.DataFrame, column: str) -> int | None:
    if column not in frame.columns:
        return None
    return int(frame[column].nunique(dropna=True))


def _identified_sales(frame: pd.DataFrame) -> float | None:
    if "order_id" not in frame.columns or "sales" not in frame.columns:
        return None
    identified = frame.loc[frame["order_id"].notna(), "sales"]
    if not identified.notna().any():
        return None
    return float(identified.sum(min_count=1))


def _single_value(values: pd.Series) -> object:
    observed = values.dropna()
    if observed.empty:
        return pd.NA
    distinct = observed.astype("string").unique()
    if len(distinct) == 1:
        return distinct[0]
    return pd.NA


def _empty_orders(frame: pd.DataFrame) -> pd.DataFrame:
    columns = ["order_id", "line_count"]
    if "sales" in frame.columns:
        columns.append("sales")
    if "profit" in frame.columns:
        columns.append("profit")
    if "order_date" in frame.columns:
        columns.append("order_date")
    if "customer_id" in frame.columns:
        columns.append("customer_id")
    return pd.DataFrame(columns=columns)


def _order_counts(frame: pd.DataFrame, period: str) -> pd.Series:
    labels = pd.Index(frame["_period"].drop_duplicates())
    if "order_id" not in frame.columns:
        return pd.Series(pd.NA, index=labels, dtype="Int64")
    identified = frame.loc[frame["order_id"].notna(), ["order_id", "order_date"]]
    if identified.empty:
        return pd.Series(0, index=labels, dtype="Int64")
    order_period = identified.groupby("order_id", sort=False)["order_date"].agg(
        lambda values: _period_label(_earliest_date(values), period)
    )
    counts = order_period.value_counts()
    return pd.Series([int(counts.get(label, 0)) for label in labels], index=labels, dtype="Int64")


def _earliest_date(values: pd.Series) -> object:
    observed = values.dropna()
    if observed.empty:
        return pd.NaT
    return observed.min()


def _period_label(value: object, period: str) -> str:
    if value is None or value is pd.NaT or pd.isna(value):
        return "Undated"
    stamp = pd.Timestamp(value)
    if period == "year":
        return f"{stamp.year:04d}"
    if period == "quarter":
        quarter = ((stamp.month - 1) // 3) + 1
        return f"{stamp.year:04d}-Q{quarter}"
    if period == "month":
        return f"{stamp.year:04d}-{stamp.month:02d}"
    return stamp.strftime("%Y-%m-%d")
