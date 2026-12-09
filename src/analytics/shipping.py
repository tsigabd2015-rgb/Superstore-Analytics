"""Shipping analytics for any canonical order-line table.

One row is one order line. Duration is ``ship_date`` minus ``order_date``,
in calendar days. It is the time from order to shipment, not a delivery time.
No delivery date or expected ship date is created.

A recorded duration is valid when both dates are present, the dates agree
across every line of the order, and the ship date is on or after the order
date. A ship date before the order date is an invalid duration. Missing dates
stay missing and are not read as zero days. An order whose lines disagree on
order date or ship date is reported as inconsistent and is not given a duration.

An order is counted in a ship mode, region, or segment only when every line
on that order records the same value. Conflicting lines keep their own sales,
and the order is not placed in any one group. Profit is the recorded profit
column. Aggregate margin is total profit divided by total sales. These figures
describe the recorded lines. They do not show that a shipping mode caused the
profit.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from src.analytics.aggregates import grouped_profit_margin, profit_margin
from src.analytics.input import AnalyticsDataError, validate_analytics_frame

DEFAULT_DURATION_THRESHOLDS: tuple[int, ...] = (0, 2, 5)
DEFAULT_THRESHOLD_DAYS = 2

_DURATION_NOTE = (
    "Duration is ship date minus order date, in calendar days. "
    "It is not a delivery time, and no delivery date or expected ship date was created."
)
_CAUSE_NOTE = "These figures describe the recorded lines. They do not show that a shipping mode caused the profit."
_ASSIGNMENT_NOTE = (
    "An order is counted in a ship mode, region, or segment only when every line records the same value. "
    "Lines with conflicting or missing values keep their own sales, and the order is not placed in one group."
)
_ORDER_DURATION_NOTE = (
    "Average, median, minimum, and maximum duration use one value per order with consistent dates. "
    "Line durations are not averaged."
)


@dataclass(frozen=True)
class ShippingOverview:
    """Line counts and order-level shipment timing. Unavailable measures are ``None``."""

    line_count: int
    order_count: int | None
    valid_order_count: int | None
    missing_ship_date_order_count: int | None
    invalid_ship_date_order_count: int | None
    missing_order_date_order_count: int | None
    inconsistent_order_count: int | None
    unidentified_line_count: int
    valid_line_count: int
    missing_ship_date_line_count: int
    invalid_ship_date_line_count: int
    missing_order_date_line_count: int
    average_order_duration_days: float | None
    median_order_duration_days: float | None
    minimum_order_duration_days: int | None
    maximum_order_duration_days: int | None
    same_day_order_share: float | None
    same_day_line_share: float | None
    thresholds: pd.DataFrame
    inconsistent_orders: pd.DataFrame
    note: str | None


@dataclass(frozen=True)
class ShippingTable:
    """A shipping grouping. Orders with conflicting labels are counted aside."""

    table: pd.DataFrame
    grouping: tuple[str, ...]
    note: str | None
    split_order_count: int
    unlabeled_line_count: int
    unlabeled_sales: float | None
    inconsistent_order_count: int | None


@dataclass(frozen=True)
class ShippingThresholds:
    """Orders within and above a duration threshold. Neither group is called late."""

    threshold_days: int
    table: pd.DataFrame
    above_threshold_order_share: float | None
    valid_order_count: int | None
    excluded_order_count: int | None
    excluded_sales: float | None
    excluded_profit: float | None
    unidentified_line_count: int
    unidentified_sales: float | None
    note: str | None


def shipping_overview(
    frame: pd.DataFrame,
    *,
    thresholds: tuple[int, ...] = DEFAULT_DURATION_THRESHOLDS,
) -> ShippingOverview:
    """Return line counts and order-level time from order date to ship date.

    Duration statistics use one value per order whose lines share one order
    date and one ship date. Duplicate lines do not add another duration.
    ``same_day_order_share`` is the share of those orders shipped on the order
    date. ``same_day_line_share`` uses each line that itself has a valid
    duration, including lines on inconsistent orders and lines with no order id.

    Args:
        frame: Canonical order lines. The object is not modified.
        thresholds: Inclusive calendar-day cutoffs. A duration equal to the
            cutoff is within it. The default cutoffs are 0, 2, and 5 days.

    Returns:
        Headline shipping figures. Order counts are ``None`` when ``order_id``
        is absent.

    Raises:
        AnalyticsDataError: ``order_date`` is missing, neither ``ship_date``
            nor ``ship_mode`` is present, a threshold is not a whole number
            of zero or more, or a present canonical column has the wrong type.
    """
    checked_thresholds = _validate_thresholds(thresholds)
    work = _prepare(frame)
    orders = _order_table(work)
    valid_orders = _valid_orders(orders)
    average, median, minimum, maximum = _duration_stats(valid_orders["duration_days"])
    valid_lines = work.loc[work["_line_status"].eq("valid"), "_duration_days"]
    notes = _base_notes(work)
    notes.append(_ORDER_DURATION_NOTE)
    notes.append(
        "same_day_order_share uses orders with one valid duration. "
        "same_day_line_share uses every line with a valid duration."
    )
    if not orders.empty and valid_orders.empty:
        notes.append("No order has one valid order-to-shipment duration.")
    if "sales" in work.columns and work["sales"].notna().any() and float(work["sales"].sum(min_count=1)) == 0:
        notes.append("Aggregate margin is undefined because total sales are zero.")
    return ShippingOverview(
        line_count=len(work),
        order_count=None if orders.empty and "order_id" not in work.columns else _order_total(work),
        valid_order_count=None if "order_id" not in work.columns else int(orders["status"].eq("valid").sum()),
        missing_ship_date_order_count=_status_count(work, orders, "missing_ship_date"),
        invalid_ship_date_order_count=_status_count(work, orders, "invalid_ship_date"),
        missing_order_date_order_count=_status_count(work, orders, "missing_order_date"),
        inconsistent_order_count=_status_count(work, orders, "inconsistent"),
        unidentified_line_count=_unidentified_lines(work),
        valid_line_count=int(work["_line_status"].eq("valid").sum()),
        missing_ship_date_line_count=int(work["_line_status"].eq("missing_ship_date").sum()),
        invalid_ship_date_line_count=int(work["_line_status"].eq("invalid_ship_date").sum()),
        missing_order_date_line_count=int(work["_line_status"].eq("missing_order_date").sum()),
        average_order_duration_days=average,
        median_order_duration_days=median,
        minimum_order_duration_days=minimum,
        maximum_order_duration_days=maximum,
        same_day_order_share=_share(int(valid_orders["duration_days"].eq(0).sum()) if not valid_orders.empty else 0, len(valid_orders)),
        same_day_line_share=_share(int(valid_lines.eq(0).sum()) if not valid_lines.empty else 0, int(valid_lines.shape[0])),
        thresholds=_threshold_table(valid_orders, checked_thresholds),
        inconsistent_orders=_inconsistent_table(orders),
        note=" ".join(notes),
    )


def shipping_mode_performance(frame: pd.DataFrame) -> ShippingTable:
    """Return orders, lines, sales, and duration for each recorded ship mode.

    Args:
        frame: Canonical order lines. The object is not modified.

    Returns:
        One row per ship mode. When ``ship_mode`` is absent, the table is
        empty and the note says no labels were created.
    """
    return _by_dimension(frame, "ship_mode")


def shipping_duration_distribution(frame: pd.DataFrame) -> ShippingTable:
    """Return one row per order-to-shipment duration in calendar days.

    Each order with a valid consistent duration contributes once. Line counts
    and sales include every line on those orders. Orders with missing, invalid,
    or inconsistent dates are not given a duration.

    Args:
        frame: Canonical order lines. The object is not modified.

    Returns:
        A table keyed by ``duration_days``.
    """
    work = _prepare(frame)
    orders = _valid_orders(_order_table(work))
    if "order_id" not in work.columns or "ship_date" not in work.columns:
        table = _empty_duration_table(work)
    elif orders.empty:
        table = _empty_duration_table(work)
    else:
        grouped = orders.groupby("duration_days", sort=True, dropna=True)
        table = pd.DataFrame({"order_count": grouped.size(), "line_count": grouped["line_count"].sum()})
        if "sales" in orders.columns:
            table["sales"] = grouped["sales"].sum(min_count=1)
        if "profit" in orders.columns:
            table["profit"] = grouped["profit"].sum(min_count=1)
        table.index.name = "duration_days"
        table = table.reset_index()
        table["duration_days"] = table["duration_days"].astype("int64")
    note = " ".join(
        (
            "Each row is one order-to-shipment duration. Order counts use one row per order. "
            "Line counts include every line on those orders.",
            _DURATION_NOTE,
            _CAUSE_NOTE,
            _exclusion_note(work, _order_table(work)),
        )
    )
    return _table_result(table, ("duration_days",), note, work, _order_table(work), dimension=None)


def shipping_delay_analysis(
    frame: pd.DataFrame,
    *,
    threshold_days: int = DEFAULT_THRESHOLD_DAYS,
) -> ShippingThresholds:
    """Split valid orders into ``within_threshold`` and ``above_threshold``.

    An order is within the threshold when its duration is less than or equal
    to ``threshold_days``. The groups are not described as early or late.

    Args:
        frame: Canonical order lines. The object is not modified.
        threshold_days: Inclusive calendar-day cutoff. The default is 2.

    Returns:
        Two groups, plus the sales on orders that have no valid duration.

    Raises:
        AnalyticsDataError: ``threshold_days`` is not a whole number of zero or more.
    """
    if isinstance(threshold_days, bool) or not isinstance(threshold_days, int) or threshold_days < 0:
        raise AnalyticsDataError(
            "The shipping threshold must be a whole number of calendar days, zero or greater.",
            code="invalid_input",
        )
    work = _prepare(frame)
    orders = _order_table(work)
    valid = _valid_orders(orders)
    notes = _base_notes(work)
    notes.append(
        f"within_threshold means the order-to-shipment duration is {threshold_days} calendar days or fewer. "
        "above_threshold means it is longer. Neither group means the shipment was late."
    )
    notes.append(_ORDER_DURATION_NOTE)
    if "order_id" not in work.columns or "ship_date" not in work.columns:
        empty = _empty_threshold_table(work)
        notes.append("Order threshold groups need order_id and ship_date. Lines were not counted as orders.")
        return ShippingThresholds(
            threshold_days,
            empty,
            None,
            None,
            None,
            None,
            None,
            _unidentified_lines(work),
            _observed_sum(work.loc[_unidentified_mask(work)], "sales"),
            " ".join(notes),
        )
    within = valid.loc[valid["duration_days"].le(threshold_days)]
    above = valid.loc[valid["duration_days"].gt(threshold_days)]
    excluded = orders.loc[orders["status"].ne("valid")] if not orders.empty else orders
    valid_count = len(valid)
    above_share = _share(len(above), valid_count)
    rows = [
        _threshold_row("within_threshold", within, valid_count, work),
        _threshold_row("above_threshold", above, valid_count, work),
    ]
    table = pd.DataFrame(rows)
    if valid_count == 0:
        notes.append("No order has one valid order-to-shipment duration, so the threshold share is undefined.")
    return ShippingThresholds(
        threshold_days=threshold_days,
        table=table,
        above_threshold_order_share=above_share,
        valid_order_count=valid_count,
        excluded_order_count=len(excluded),
        excluded_sales=_observed_sum(excluded, "sales"),
        excluded_profit=_observed_sum(excluded, "profit"),
        unidentified_line_count=_unidentified_lines(work),
        unidentified_sales=_observed_sum(work.loc[_unidentified_mask(work)], "sales"),
        note=" ".join(notes),
    )


def shipping_by_region(frame: pd.DataFrame) -> ShippingTable:
    """Return shipping duration and performance for each recorded region.

    Args:
        frame: Canonical order lines. The object is not modified.

    Returns:
        One row per region. Lines with no region are unlabeled. When
        ``region`` is absent, the table is empty and the note says so.
    """
    return _by_dimension(frame, "region")


def shipping_by_customer_segment(frame: pd.DataFrame) -> ShippingTable:
    """Return shipping duration and performance for each recorded segment.

    The canonical field is ``segment``. No segment name is created when that
    column is absent or a line has no segment.

    Args:
        frame: Canonical order lines. The object is not modified.

    Returns:
        One row per segment, or an empty table with an explanatory note.
    """
    return _by_dimension(frame, "segment")


def _by_dimension(frame: pd.DataFrame, dimension: str) -> ShippingTable:
    work = _prepare(frame)
    orders = _order_table(work)
    label = {"ship_mode": "Ship mode", "region": "Region", "segment": "Segment"}[dimension]
    if dimension not in work.columns:
        note = f"{label} is unavailable. No {dimension} labels were created."
        return ShippingTable(pd.DataFrame(), (dimension,), note, 0, 0, None, _status_count(work, orders, "inconsistent"))
    labels, split_count = _labels(work, dimension)
    if "order_id" in work.columns and not orders.empty:
        orders = orders.copy()
        orders[dimension] = orders["order_id"].map(labels)
    named_lines = work.loc[work[dimension].notna()].copy()
    if named_lines.empty:
        table = _empty_group_table(work, dimension)
    else:
        table = _group_lines(named_lines, dimension)
        table = _attach_order_measures(table, orders, dimension, work)
    if not table.empty:
        table = table.sort_values([dimension], kind="mergesort").reset_index(drop=True)
    unlabeled = work.loc[work[dimension].isna()]
    note = " ".join(
        (
            f"Rows are grouped by {dimension}.",
            _DURATION_NOTE,
            _ORDER_DURATION_NOTE,
            _ASSIGNMENT_NOTE,
            _CAUSE_NOTE,
            _split_note(split_count),
        )
    )
    return ShippingTable(
        table=_display(table, dimension, work),
        grouping=(dimension,),
        note=note,
        split_order_count=split_count,
        unlabeled_line_count=len(unlabeled),
        unlabeled_sales=_observed_sum(unlabeled, "sales"),
        inconsistent_order_count=_status_count(work, orders, "inconsistent"),
    )


def _prepare(frame: pd.DataFrame) -> pd.DataFrame:
    checked = validate_analytics_frame(frame)
    if "order_date" not in checked.columns or not ({"ship_date", "ship_mode"} & set(checked.columns)):
        raise AnalyticsDataError(
            "Shipping analytics needs order_date and at least one of ship_date or ship_mode.",
            code="missing_field",
        )
    work = checked.copy()
    work["_order_day"] = work["order_date"].dt.normalize()
    if "ship_date" in work.columns:
        work["_ship_day"] = work["ship_date"].dt.normalize()
    else:
        work["_ship_day"] = pd.Series(pd.NaT, index=work.index, dtype="datetime64[ns]")
    work["_duration_days"] = _line_durations(work["_order_day"], work["_ship_day"])
    work["_line_status"] = _line_status(work["_order_day"], work["_ship_day"])
    return work


def _line_durations(order_day: pd.Series, ship_day: pd.Series) -> pd.Series:
    duration = (ship_day - order_day).dt.days
    invalid = order_day.isna() | ship_day.isna() | ship_day.lt(order_day)
    duration = duration.mask(invalid)
    return duration.astype("Int64")


def _line_status(order_day: pd.Series, ship_day: pd.Series) -> pd.Series:
    status = pd.Series("valid", index=order_day.index, dtype="object")
    status = status.mask(order_day.isna(), "missing_order_date")
    status = status.mask(order_day.notna() & ship_day.isna(), "missing_ship_date")
    status = status.mask(order_day.notna() & ship_day.notna() & ship_day.lt(order_day), "invalid_ship_date")
    return status


def _order_table(work: pd.DataFrame) -> pd.DataFrame:
    columns = _order_columns(work)
    if "order_id" not in work.columns:
        return pd.DataFrame(columns=columns)
    identified = work.loc[work["order_id"].notna()].copy()
    if identified.empty:
        return pd.DataFrame(columns=columns)
    identified["_missing_order"] = identified["_order_day"].isna()
    identified["_missing_ship"] = identified["_ship_day"].isna()
    grouped = identified.groupby("order_id", sort=False)
    orders = pd.DataFrame({"line_count": grouped.size()})
    orders["order_date_values"] = grouped["_order_day"].nunique(dropna=True)
    orders["ship_date_values"] = grouped["_ship_day"].nunique(dropna=True)
    orders["missing_order_lines"] = grouped["_missing_order"].sum()
    orders["missing_ship_lines"] = grouped["_missing_ship"].sum()
    orders["order_day"] = grouped["_order_day"].min()
    orders["ship_day"] = grouped["_ship_day"].min()
    if "sales" in identified.columns:
        orders["sales"] = grouped["sales"].sum(min_count=1)
    if "profit" in identified.columns:
        orders["profit"] = grouped["profit"].sum(min_count=1)
    if "sales" in identified.columns and "profit" in identified.columns:
        paired = identified.loc[identified["sales"].notna() & identified["profit"].notna()]
        orders["paired_sales"] = paired.groupby("order_id", sort=False)["sales"].sum().reindex(orders.index)
        orders["paired_profit"] = paired.groupby("order_id", sort=False)["profit"].sum().reindex(orders.index)
    orders = orders.reset_index()
    orders["status"] = orders.apply(_order_status, axis=1)
    orders["reason"] = orders.apply(_inconsistency_reason, axis=1)
    duration = (orders["ship_day"] - orders["order_day"]).dt.days
    orders["duration_days"] = duration.where(orders["status"].eq("valid")).astype("Int64")
    return orders


def _order_columns(work: pd.DataFrame) -> list[str]:
    columns = [
        "order_id",
        "line_count",
        "order_date_values",
        "ship_date_values",
        "missing_order_lines",
        "missing_ship_lines",
        "order_day",
        "ship_day",
        "status",
        "reason",
        "duration_days",
    ]
    if "sales" in work.columns:
        columns.append("sales")
    if "profit" in work.columns:
        columns.append("profit")
    return columns


def _order_status(row: pd.Series) -> str:
    order_conflict = row["order_date_values"] > 1 or (row["missing_order_lines"] > 0 and row["order_date_values"] > 0)
    ship_conflict = row["ship_date_values"] > 1 or (row["missing_ship_lines"] > 0 and row["ship_date_values"] > 0)
    if order_conflict or ship_conflict:
        return "inconsistent"
    if row["order_date_values"] == 0:
        return "missing_order_date"
    if row["ship_date_values"] == 0:
        return "missing_ship_date"
    if row["ship_day"] < row["order_day"]:
        return "invalid_ship_date"
    return "valid"


def _inconsistency_reason(row: pd.Series) -> object:
    if row["status"] != "inconsistent":
        return pd.NA
    reasons: list[str] = []
    if row["order_date_values"] > 1:
        reasons.append("order dates differ across lines")
    if row["missing_order_lines"] > 0 and row["order_date_values"] > 0:
        reasons.append("some lines have no order date")
    if row["ship_date_values"] > 1:
        reasons.append("ship dates differ across lines")
    if row["missing_ship_lines"] > 0 and row["ship_date_values"] > 0:
        reasons.append("some lines have no ship date")
    return "; ".join(reasons)


def _valid_orders(orders: pd.DataFrame) -> pd.DataFrame:
    if orders.empty or "status" not in orders.columns:
        return orders.iloc[0:0]
    return orders.loc[orders["status"].eq("valid")].copy()


def _labels(work: pd.DataFrame, column: str) -> tuple[pd.Series, int]:
    if "order_id" not in work.columns or column not in work.columns:
        return pd.Series(dtype="object"), 0
    located = work.loc[work["order_id"].notna(), ["order_id", column]].copy()
    if located.empty:
        return pd.Series(dtype="object"), 0
    distinct = located.groupby("order_id", sort=False)[column].nunique(dropna=True)
    missing = located[column].isna().groupby(located["order_id"], sort=False).sum()
    observed = located.loc[located[column].notna()]
    first = observed.groupby("order_id", sort=False)[column].first() if not observed.empty else pd.Series(dtype="object")
    stable = distinct.eq(1) & missing.eq(0)
    labels = first.where(stable.reindex(first.index).fillna(False))
    return labels, int(distinct.gt(1).sum())


def _group_lines(lines: pd.DataFrame, dimension: str) -> pd.DataFrame:
    grouped = lines.groupby(dimension, sort=False, dropna=True)
    table = pd.DataFrame({"line_count": grouped.size()})
    if "sales" in lines.columns:
        table["sales"] = grouped["sales"].sum(min_count=1)
    if "profit" in lines.columns:
        table["profit"] = grouped["profit"].sum(min_count=1)
        if "sales" in table.columns:
            table["profit_margin"] = grouped_profit_margin(lines, (dimension,), table.index)
    for status, name in (
        ("missing_ship_date", "missing_ship_date_line_count"),
        ("missing_order_date", "missing_order_date_line_count"),
        ("invalid_ship_date", "invalid_ship_date_line_count"),
    ):
        counts = lines.loc[lines["_line_status"].eq(status)].groupby(dimension, sort=False, dropna=True).size()
        table[name] = counts.reindex(table.index).fillna(0).astype("int64")
    table.index.name = dimension
    return table.reset_index()


def _attach_order_measures(
    table: pd.DataFrame,
    orders: pd.DataFrame,
    dimension: str,
    population: pd.DataFrame,
) -> pd.DataFrame:
    if "order_id" not in population.columns:
        return table
    result = table.copy()
    if orders.empty or dimension not in orders.columns:
        result["order_count"] = 0
        for name in (
            "average_order_duration_days",
            "median_order_duration_days",
            "minimum_order_duration_days",
            "maximum_order_duration_days",
        ):
            result[name] = pd.NA
        for name in (
            "missing_ship_date_order_count",
            "missing_order_date_order_count",
            "invalid_ship_date_order_count",
            "inconsistent_date_order_count",
        ):
            result[name] = 0
        return result
    assigned = orders.loc[orders[dimension].notna()]
    order_counts = assigned.groupby(dimension, sort=False).size()
    result["order_count"] = result[dimension].map(order_counts).fillna(0).astype("int64")
    valid = assigned.loc[assigned["status"].eq("valid")]
    if valid.empty:
        stats = pd.DataFrame(index=result.index)
        for name in (
            "average_order_duration_days",
            "median_order_duration_days",
            "minimum_order_duration_days",
            "maximum_order_duration_days",
        ):
            stats[name] = pd.NA
    else:
        grouped = valid.groupby(dimension, sort=False)["duration_days"]
        stats = pd.DataFrame(
            {
                "average_order_duration_days": grouped.mean(),
                "median_order_duration_days": grouped.median(),
                "minimum_order_duration_days": grouped.min(),
                "maximum_order_duration_days": grouped.max(),
            }
        )
    for name in stats.columns:
        result[name] = result[dimension].map(stats[name]) if name in stats.columns else pd.NA
    for status, name in (
        ("missing_ship_date", "missing_ship_date_order_count"),
        ("missing_order_date", "missing_order_date_order_count"),
        ("invalid_ship_date", "invalid_ship_date_order_count"),
        ("inconsistent", "inconsistent_date_order_count"),
    ):
        counts = assigned.loc[assigned["status"].eq(status)].groupby(dimension, sort=False).size()
        result[name] = result[dimension].map(counts).fillna(0).astype("int64")
    return result


def _threshold_table(valid_orders: pd.DataFrame, thresholds: tuple[int, ...]) -> pd.DataFrame:
    rows = []
    total = len(valid_orders)
    for threshold in thresholds:
        count = int(valid_orders["duration_days"].le(threshold).sum()) if total else 0
        rows.append(
            {
                "threshold_days": threshold,
                "order_count": count,
                "order_share": _share(count, total),
            }
        )
    return pd.DataFrame(rows)


def _threshold_row(name: str, orders: pd.DataFrame, valid_count: int, population: pd.DataFrame) -> dict[str, object]:
    average, _median, _minimum, _maximum = _duration_stats(orders["duration_days"] if not orders.empty else pd.Series(dtype="Int64"))
    row: dict[str, object] = {
        "group": name,
        "order_count": len(orders),
        "line_count": int(orders["line_count"].sum()) if not orders.empty else 0,
        "average_order_duration_days": average,
        "order_share": _share(len(orders), valid_count),
    }
    if "sales" in population.columns:
        row["sales"] = 0.0 if orders.empty else _observed_sum(orders, "sales")
    if "profit" in population.columns:
        profit = 0.0 if orders.empty else _observed_sum(orders, "profit")
        row["profit"] = profit
        if "sales" in population.columns:
            if orders.empty or "paired_profit" not in orders.columns:
                paired_profit = None
                paired_sales = None
            else:
                paired_profit = _observed_sum(orders, "paired_profit")
                paired_sales = _observed_sum(orders, "paired_sales")
            margin, _note = profit_margin(paired_profit, paired_sales)
            row["profit_margin"] = margin
    return row


def _inconsistent_table(orders: pd.DataFrame) -> pd.DataFrame:
    columns = ["order_id", "reason"]
    if orders.empty or "status" not in orders.columns:
        return pd.DataFrame(columns=columns)
    found = orders.loc[orders["status"].eq("inconsistent"), columns].copy()
    if found.empty:
        return pd.DataFrame(columns=columns)
    return found.sort_values(["order_id"], kind="mergesort").reset_index(drop=True)


def _table_result(
    table: pd.DataFrame,
    grouping: tuple[str, ...],
    note: str,
    work: pd.DataFrame,
    orders: pd.DataFrame,
    *,
    dimension: str | None,
) -> ShippingTable:
    del dimension
    return ShippingTable(
        table=table,
        grouping=grouping,
        note=note,
        split_order_count=0,
        unlabeled_line_count=0,
        unlabeled_sales=None,
        inconsistent_order_count=_status_count(work, orders, "inconsistent"),
    )


def _empty_duration_table(work: pd.DataFrame) -> pd.DataFrame:
    columns = ["duration_days", "order_count", "line_count"]
    if "sales" in work.columns:
        columns.append("sales")
    if "profit" in work.columns:
        columns.append("profit")
    return pd.DataFrame(columns=columns)


def _empty_threshold_table(work: pd.DataFrame) -> pd.DataFrame:
    columns = ["group", "order_count", "line_count", "average_order_duration_days", "order_share"]
    if "sales" in work.columns:
        columns.append("sales")
    if "profit" in work.columns:
        columns.extend(["profit", "profit_margin"])
    return pd.DataFrame(columns=columns)


def _empty_group_table(work: pd.DataFrame, dimension: str) -> pd.DataFrame:
    columns = [dimension, "line_count"]
    if "sales" in work.columns:
        columns.append("sales")
    if "profit" in work.columns and "sales" in work.columns:
        columns.extend(["profit", "profit_margin"])
    return pd.DataFrame(columns=columns)


def _display(table: pd.DataFrame, dimension: str, population: pd.DataFrame) -> pd.DataFrame:
    preferred = [
        dimension,
        "order_count",
        "line_count",
        "sales",
        "profit",
        "profit_margin",
        "average_order_duration_days",
        "median_order_duration_days",
        "minimum_order_duration_days",
        "maximum_order_duration_days",
        "missing_ship_date_line_count",
        "missing_order_date_line_count",
        "invalid_ship_date_line_count",
        "missing_ship_date_order_count",
        "missing_order_date_order_count",
        "invalid_ship_date_order_count",
        "inconsistent_date_order_count",
    ]
    del population
    columns = [name for name in preferred if name in table.columns]
    return table.loc[:, columns].reset_index(drop=True)


def _base_notes(work: pd.DataFrame) -> list[str]:
    notes = [
        _DURATION_NOTE,
        "Missing dates are excluded from duration and are not treated as zero days.",
        "A ship date earlier than the order date is an invalid duration and is excluded.",
        "An order whose lines do not share one order date and one ship date is inconsistent and is not given a duration.",
        _CAUSE_NOTE,
    ]
    if "ship_date" not in work.columns:
        notes.append("ship_date is absent, so order-to-shipment duration was not calculated.")
    if "order_id" not in work.columns:
        notes.append("Unique orders need order_id. Lines were not counted as orders.")
    if "profit" not in work.columns:
        notes.append("Profit is unavailable, so margin was not calculated from other fields.")
    return notes


def _exclusion_note(work: pd.DataFrame, orders: pd.DataFrame) -> str:
    if "order_id" not in work.columns:
        return "Unique orders need order_id. Lines were not counted as orders."
    if "ship_date" not in work.columns:
        return "ship_date is absent, so no duration was calculated."
    missing_ship = _status_count(work, orders, "missing_ship_date") or 0
    invalid = _status_count(work, orders, "invalid_ship_date") or 0
    missing_order = _status_count(work, orders, "missing_order_date") or 0
    inconsistent = _status_count(work, orders, "inconsistent") or 0
    return (
        f"Orders excluded from the distribution: {missing_ship} with no ship date, "
        f"{invalid} with a ship date before the order date, {missing_order} with no order date, "
        f"and {inconsistent} with inconsistent dates."
    )


def _split_note(split_count: int) -> str:
    if split_count == 1:
        return "1 order has conflicting values and is not counted in a group's order total."
    if split_count > 1:
        return f"{split_count} orders have conflicting values and are not counted in a group's order total."
    return "No order has conflicting values in this grouping."


def _status_count(work: pd.DataFrame, orders: pd.DataFrame, status: str) -> int | None:
    if "order_id" not in work.columns:
        return None
    if orders.empty:
        return 0
    return int(orders["status"].eq(status).sum())


def _order_total(work: pd.DataFrame) -> int | None:
    if "order_id" not in work.columns:
        return None
    return int(work["order_id"].nunique(dropna=True))


def _unidentified_lines(work: pd.DataFrame) -> int:
    return int(_unidentified_mask(work).sum())


def _unidentified_mask(work: pd.DataFrame) -> pd.Series:
    if "order_id" not in work.columns:
        return pd.Series(True, index=work.index)
    return work["order_id"].isna()


def _duration_stats(values: pd.Series) -> tuple[float | None, float | None, int | None, int | None]:
    clean = values.dropna()
    if clean.empty:
        return None, None, None, None
    return float(clean.mean()), float(clean.median()), int(clean.min()), int(clean.max())


def _share(count: int, total: int) -> float | None:
    if total == 0:
        return None
    return count / total


def _observed_sum(frame: pd.DataFrame, column: str) -> float | None:
    if frame.empty or column not in frame.columns or not frame[column].notna().any():
        return None
    return float(frame[column].sum(min_count=1))


def _validate_thresholds(thresholds: tuple[int, ...]) -> tuple[int, ...]:
    if not isinstance(thresholds, tuple) or not thresholds:
        raise AnalyticsDataError(
            "Shipping thresholds must contain at least one whole number of days.",
            code="invalid_input",
        )
    checked: list[int] = []
    for value in thresholds:
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise AnalyticsDataError(
                "Each shipping threshold must be a whole number of calendar days, zero or greater.",
                code="invalid_input",
            )
        checked.append(value)
    if len(set(checked)) != len(checked):
        raise AnalyticsDataError("Shipping thresholds must be unique.", code="invalid_input")
    return tuple(sorted(checked))
