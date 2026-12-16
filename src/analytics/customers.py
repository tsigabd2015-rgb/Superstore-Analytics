"""Customer analytics for any canonical order-line table.

One row is one order line. Customers are identified by ``customer_id``. Lines
with no customer id are excluded and are not grouped into a customer. An
order whose lines name more than one customer id is ambiguous: those lines
are excluded from every customer and are not given to one of the ids.

Order metrics are calculated after lines have been summed to one row per
order. Frequency is the number of unambiguous orders. Recency uses a
reference date one day after the latest recorded order date, or a date
supplied by the caller. The current system date is not used.

RFM segments are analytical heuristics for the customers in the table. They
are not a universal classification.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from src.analytics.aggregates import grouped_profit_margin, profit_contribution_note, profit_contribution_share, summarise_lines
from src.analytics.input import AnalyticsDataError, validate_analytics_frame

_SEGMENT_RULES = (
    "Champions: recency, frequency, and monetary scores are all 4 or 5. "
    "Loyal Customers: frequency is 4 or 5, monetary is 3 or higher, and recency is 3 or higher. "
    "Potential Loyalists: recency is 4 or 5, and frequency and monetary are both 2 or higher. "
    "Recent Customers: recency is 4 or 5 and frequency is 1. "
    "At Risk: recency is 1 or 2, and frequency and monetary are both 3 or higher. "
    "Hibernating: recency is 1 or 2 and frequency is 1 or 2. "
    "Other Customers: any remaining score pattern, or any customer with a missing score. "
    "Rules are applied in this order. These segments are heuristics, not a universal classification."
)
_SCORING_METHOD = (
    "Scores are quintiles from 1 to 5 based on average percentile ranks. "
    "Tied customers share a score. "
    "A score of 5 is the most recent, the highest frequency, or the highest sales. "
    "A dimension is left unscored when fewer than five customers have a value or the value does not vary."
)


@dataclass(frozen=True)
class CustomerOverview:
    """Headline customer figures. Unavailable order metrics are ``None``."""

    customer_count: int
    sales_total: float | None
    identified_sales: float | None
    profit_total: float | None
    identified_profit: float | None
    average_sales_per_customer: float | None
    average_orders_per_customer: float | None
    repeat_customer_count: int | None
    repeat_customer_share: float | None
    unidentified_line_count: int
    ambiguous_order_count: int
    note: str | None


@dataclass(frozen=True)
class CustomerTable:
    """Customer totals and the rule used to assign lines."""

    table: pd.DataFrame
    note: str | None
    reference_date: pd.Timestamp | None
    reference_source: str
    unidentified_line_count: int
    unidentified_sales: float | None
    ambiguous_order_count: int


@dataclass(frozen=True)
class CustomerOrderAnalysis:
    """Orders after line items have been summed, plus the customers they belong to."""

    orders: pd.DataFrame
    customers: pd.DataFrame
    ambiguous_orders: pd.DataFrame
    note: str | None


@dataclass(frozen=True)
class RfmResult:
    """Recency, frequency, monetary scores, and heuristic segments."""

    table: pd.DataFrame
    reference_date: pd.Timestamp | None
    reference_source: str
    note: str


def customer_overview(frame: pd.DataFrame) -> CustomerOverview:
    """Return identified-customer counts, sales, and repeat behaviour.

    Average sales divides sales on lines assigned to a customer by the number
    of identified customers. Repeat customers have at least two unambiguous
    orders. Lines with no customer id are counted separately.

    Args:
        frame: Canonical order lines. The object is not modified.

    Returns:
        Headline customer figures.

    Raises:
        AnalyticsDataError: ``customer_id``, ``order_date``, or ``sales`` is
            missing, or a present canonical column has the wrong type.
    """
    facts = _customer_facts(frame, reference_date=None)
    customers = facts.customers
    count = len(customers)
    identified_sales = _series_total(customers["sales"]) if count else None
    identified_profit = _series_total(customers["profit"]) if count and "profit" in customers.columns else None
    average_sales = None
    if count and identified_sales is not None:
        average_sales = identified_sales / count
    average_orders = None
    repeat_count = None
    repeat_share = None
    if facts.has_order_id and count:
        repeat_count = int(customers["repeat_customer"].fillna(False).sum())
        repeat_share = repeat_count / count
        average_orders = float(customers["order_count"].sum()) / count
    totals = summarise_lines(facts.checked)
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
        unidentified_line_count=facts.unidentified_line_count,
        ambiguous_order_count=facts.ambiguous_order_count,
        note=facts.note,
    )


def customer_performance(frame: pd.DataFrame, *, reference_date: object | None = None) -> CustomerTable:
    """Return one row per identified customer.

    Sales include every eligible line. Average order value divides the sum of
    unambiguous order totals by the number of those orders. A customer name is
    shown only when every recorded name for that id is the same.

    Args:
        frame: Canonical order lines. The object is not modified.
        reference_date: Calendar date used for days since the latest order.
            The default is one day after the latest recorded order date.

    Returns:
        Customer totals, order metrics, contribution, and the reference date.

    Raises:
        AnalyticsDataError: Required customer fields are missing, a column has
            the wrong type, or ``reference_date`` is not a naive calendar date.
    """
    facts = _customer_facts(frame, reference_date=reference_date)
    table = _add_contribution(facts.customers, facts.checked)
    return CustomerTable(
        table=table,
        note=facts.note,
        reference_date=facts.reference_date,
        reference_source=facts.reference_source,
        unidentified_line_count=facts.unidentified_line_count,
        unidentified_sales=facts.unidentified_sales,
        ambiguous_order_count=facts.ambiguous_order_count,
    )


def customer_contribution(frame: pd.DataFrame, *, reference_date: object | None = None) -> CustomerTable:
    """Return customer sales and profit contribution, including the cumulative sales share.

    Args:
        frame: Canonical order lines. The object is not modified.
        reference_date: Calendar date used for days since the latest order.

    Returns:
        The customer performance table sorted by sales rank.
    """
    return customer_performance(frame, reference_date=reference_date)


def customer_orders(frame: pd.DataFrame) -> CustomerOrderAnalysis:
    """Return one row per unambiguous order and the order metrics of each customer.

    Lines are summed to orders before customer averages are calculated. An
    order with more than one customer id is returned in ``ambiguous_orders``
    and is excluded from both tables.

    Args:
        frame: Canonical order lines. The object is not modified.

    Returns:
        Assigned orders, per-customer order metrics, and ambiguous orders.

    Raises:
        AnalyticsDataError: ``order_id`` is missing. Lines are not treated as
            orders.
    """
    checked = _require_orders(frame)
    facts = _customer_facts(checked, reference_date=None)
    customers = facts.customers.loc[:, _order_customer_columns(facts.customers)].reset_index(drop=True)
    return CustomerOrderAnalysis(
        orders=facts.orders.reset_index(drop=True),
        customers=customers,
        ambiguous_orders=facts.ambiguous,
        note=facts.note,
    )


def ambiguous_orders(frame: pd.DataFrame) -> pd.DataFrame:
    """Return orders whose lines name more than one customer id.

    Each customer id stays on its own row. The order is not assigned to either
    customer. A missing customer id does not create an extra customer.

    Args:
        frame: Canonical order lines. The object is not modified.

    Returns:
        One row per ambiguous order and customer id. The result is empty when
        ``order_id`` is absent or no order conflicts.
    """
    checked = _require_customer(frame)
    return _ambiguous_table(checked)


def top_customers(frame: pd.DataFrame, *, limit: int = 10) -> pd.DataFrame:
    """Return the highest-sales customers.

    Args:
        frame: Canonical order lines. The object is not modified.
        limit: Maximum number of customers. Ties are broken by customer id.

    Returns:
        Up to ``limit`` customers in sales-rank order.
    """
    count = _positive_limit(limit)
    return customer_performance(frame).table.head(count).reset_index(drop=True)


def top_customers_by_profit(frame: pd.DataFrame, *, limit: int = 10) -> pd.DataFrame:
    """Return the highest-profit customers.

    Args:
        frame: Canonical order lines. The object is not modified.
        limit: Maximum number of customers.

    Returns:
        Up to ``limit`` customers with recorded profit, highest profit first.

    Raises:
        AnalyticsDataError: The profit column is absent.
    """
    count = _positive_limit(limit)
    checked = _require_profit(frame)
    table = customer_performance(checked).table
    ranked = table.loc[table["profit"].notna()].sort_values(
        ["profit", "customer_id"],
        ascending=[False, True],
        kind="mergesort",
    )
    return ranked.head(count).reset_index(drop=True)


def top_customers_by_orders(frame: pd.DataFrame, *, limit: int = 10) -> pd.DataFrame:
    """Return the customers with the most unambiguous orders.

    Args:
        frame: Canonical order lines. The object is not modified.
        limit: Maximum number of customers.

    Returns:
        Up to ``limit`` customers, highest order count first.

    Raises:
        AnalyticsDataError: ``order_id`` is missing.
    """
    count = _positive_limit(limit)
    checked = _require_orders(frame)
    table = customer_performance(checked).table
    ranked = table.loc[table["order_count"].notna()].sort_values(
        ["order_count", "customer_id"],
        ascending=[False, True],
        kind="mergesort",
    )
    return ranked.head(count).reset_index(drop=True)


def customer_rfm(frame: pd.DataFrame, *, reference_date: object | None = None) -> RfmResult:
    """Return recency, frequency, monetary value, scores, and a heuristic segment.

    Recency is the number of days from the reference date to the customer's
    latest unambiguous order. Frequency is the number of those orders.
    Monetary value is the customer's eligible sales. The default reference
    date is one day after the latest order date in the table.

    Args:
        frame: Canonical order lines. The object is not modified.
        reference_date: Naive calendar date. When omitted, the reference is
            one day after the latest recorded order date.

    Returns:
        One row per identified customer, the reference date, and the scoring note.

    Raises:
        AnalyticsDataError: ``order_id`` is missing or the reference date is
            not a naive calendar date.
    """
    checked = _require_orders(frame)
    facts = _customer_facts(checked, reference_date=reference_date)
    table = facts.customers.copy()
    table["recency_days"] = table["days_since_last_purchase"]
    table["frequency"] = table["order_count"]
    table["monetary"] = table["sales"]
    recency_scores, recency_reason = _quintile_scores(table["recency_days"], higher_is_better=False)
    frequency_scores, frequency_reason = _quintile_scores(table["frequency"], higher_is_better=True)
    monetary_scores, monetary_reason = _quintile_scores(table["monetary"], higher_is_better=True)
    table["recency_score"] = recency_scores
    table["frequency_score"] = frequency_scores
    table["monetary_score"] = monetary_scores
    table["segment"] = [
        assign_customer_segment(recency, frequency, monetary)
        for recency, frequency, monetary in zip(
            table["recency_score"],
            table["frequency_score"],
            table["monetary_score"],
            strict=True,
        )
    ]
    notes = [facts.note or "", _reference_note(facts.reference_date, facts.reference_source), _SCORING_METHOD]
    notes.extend(
        _score_reason(label, reason)
        for label, reason in (
            ("Recency", recency_reason),
            ("Frequency", frequency_reason),
            ("Monetary", monetary_reason),
        )
        if reason
    )
    notes.append(_SEGMENT_RULES)
    columns = ["customer_id"]
    if "customer_name" in table.columns:
        columns.extend(["customer_name", "name_conflict"])
    columns.extend(
        [
            "recency_days",
            "frequency",
            "monetary",
            "recency_score",
            "frequency_score",
            "monetary_score",
            "segment",
        ]
    )
    ordered = table.sort_values(["monetary", "customer_id"], ascending=[False, True], na_position="last", kind="mergesort")
    return RfmResult(
        table=ordered.loc[:, columns].reset_index(drop=True),
        reference_date=facts.reference_date,
        reference_source=facts.reference_source,
        note=" ".join(note for note in notes if note),
    )


def assign_customer_segment(recency_score: object, frequency_score: object, monetary_score: object) -> str:
    """Return the heuristic segment for three RFM scores.

    The first matching rule wins. A missing score returns ``Other Customers``.

    Args:
        recency_score: Recency quintile from 1 to 5, where 5 is most recent.
        frequency_score: Frequency quintile from 1 to 5, where 5 is most orders.
        monetary_score: Monetary quintile from 1 to 5, where 5 is highest sales.

    Returns:
        One of the documented segment names.
    """
    if pd.isna(recency_score) or pd.isna(frequency_score) or pd.isna(monetary_score):
        return "Other Customers"
    recency = int(recency_score)
    frequency = int(frequency_score)
    monetary = int(monetary_score)
    if recency >= 4 and frequency >= 4 and monetary >= 4:
        return "Champions"
    if frequency >= 4 and monetary >= 3 and recency >= 3:
        return "Loyal Customers"
    if recency >= 4 and frequency >= 2 and monetary >= 2:
        return "Potential Loyalists"
    if recency >= 4 and frequency == 1:
        return "Recent Customers"
    if recency <= 2 and frequency >= 3 and monetary >= 3:
        return "At Risk"
    if recency <= 2 and frequency <= 2:
        return "Hibernating"
    return "Other Customers"


def _customer_facts(frame: pd.DataFrame, *, reference_date: object | None) -> "_Facts":
    checked = _require_customer(frame)
    reference, source = _resolve_reference(checked, reference_date)
    ambiguous_ids = _ambiguous_ids(checked)
    single_map = _single_customer_map(checked)
    eligible = _eligible_lines(checked, ambiguous_ids, single_map)
    customers = _aggregate_customers(eligible, checked)
    orders = _aggregate_assigned_orders(eligible, checked)
    customers = _attach_orders(customers, orders, checked, reference)
    ambiguous = _ambiguous_table(checked, ambiguous_ids)
    unidentified = _unidentified_lines(checked, ambiguous_ids, single_map)
    note = _customer_note(checked, unidentified, ambiguous)
    return _Facts(
        checked=checked,
        customers=customers,
        orders=orders,
        ambiguous=ambiguous,
        reference_date=reference,
        reference_source=source,
        has_order_id="order_id" in checked.columns,
        unidentified_line_count=len(unidentified),
        unidentified_sales=_observed_sum(unidentified, "sales"),
        ambiguous_order_count=int(ambiguous["order_id"].nunique()) if not ambiguous.empty else 0,
        note=note,
    )


@dataclass(frozen=True)
class _Facts:
    checked: pd.DataFrame
    customers: pd.DataFrame
    orders: pd.DataFrame
    ambiguous: pd.DataFrame
    reference_date: pd.Timestamp | None
    reference_source: str
    has_order_id: bool
    unidentified_line_count: int
    unidentified_sales: float | None
    ambiguous_order_count: int
    note: str


def _aggregate_customers(eligible: pd.DataFrame, available: pd.DataFrame) -> pd.DataFrame:
    columns = _customer_columns(available)
    if eligible.empty:
        return pd.DataFrame(columns=columns)
    grouped = eligible.groupby("customer_id", dropna=False, sort=False)
    table = grouped.size().rename("line_count").to_frame()
    table["sales"] = grouped["sales"].sum(min_count=1)
    if "profit" in available.columns:
        table["profit"] = grouped["profit"].sum(min_count=1)
        table["profit_margin"] = grouped_profit_margin(eligible, ("customer_id",), table.index)
    if "quantity" in available.columns:
        table["quantity"] = grouped["quantity"].sum(min_count=1)
    if "customer_name" in available.columns:
        table["customer_name"] = grouped["customer_name"].agg(_consistent_name)
        table["name_conflict"] = grouped["customer_name"].agg(_names_conflict)
    table.index.name = "customer_id"
    return table.reset_index()


def _aggregate_assigned_orders(eligible: pd.DataFrame, available: pd.DataFrame) -> pd.DataFrame:
    columns = ["order_id", "customer_id", "line_count", "sales", "order_date"]
    if "profit" in available.columns:
        columns.append("profit")
    if "quantity" in available.columns:
        columns.append("quantity")
    if "order_id" not in available.columns or eligible.empty:
        return pd.DataFrame(columns=columns)
    order_lines = eligible.loc[eligible["order_id"].notna()]
    if order_lines.empty:
        return pd.DataFrame(columns=columns)
    grouped = order_lines.groupby("order_id", dropna=False, sort=False)
    orders = grouped.size().rename("line_count").to_frame()
    orders["sales"] = grouped["sales"].sum(min_count=1)
    orders["customer_id"] = grouped["customer_id"].agg(_consistent_name)
    orders["order_date"] = grouped["order_date"].min()
    if "profit" in available.columns:
        orders["profit"] = grouped["profit"].sum(min_count=1)
    if "quantity" in available.columns:
        orders["quantity"] = grouped["quantity"].sum(min_count=1)
    orders.index.name = "order_id"
    return orders.reset_index().loc[:, columns]


def _attach_orders(
    customers: pd.DataFrame,
    orders: pd.DataFrame,
    available: pd.DataFrame,
    reference: pd.Timestamp | None,
) -> pd.DataFrame:
    if customers.empty:
        return customers
    if "order_id" not in available.columns:
        customers["order_count"] = pd.Series(pd.NA, index=customers.index, dtype="Int64")
        customers["order_sales"] = pd.NA
        customers["average_order_value"] = pd.NA
        customers["first_order_date"] = pd.NaT
        customers["latest_order_date"] = pd.NaT
        customers["days_since_last_purchase"] = pd.NA
        customers["repeat_customer"] = pd.NA
        return customers
    if orders.empty:
        counts = pd.Series(0, index=customers["customer_id"], dtype="Int64")
        order_sales = pd.Series(pd.NA, index=customers["customer_id"], dtype="Float64")
        first = pd.Series(pd.NaT, index=customers["customer_id"])
        latest = pd.Series(pd.NaT, index=customers["customer_id"])
    else:
        grouped = orders.groupby("customer_id", dropna=False, sort=False)
        counts = grouped.size().astype("Int64")
        order_sales = grouped["sales"].sum(min_count=1)
        first = grouped["order_date"].min()
        latest = grouped["order_date"].max()
    aligned = customers["customer_id"]
    customers["order_count"] = aligned.map(counts).fillna(0).astype("Int64")
    customers["order_sales"] = aligned.map(order_sales)
    customers["first_order_date"] = aligned.map(first)
    customers["latest_order_date"] = aligned.map(latest)
    customers["average_order_value"] = [
        _average_order_value(sales, count)
        for sales, count in zip(customers["order_sales"], customers["order_count"], strict=True)
    ]
    customers["days_since_last_purchase"] = [
        _days_since(latest_date, reference) for latest_date in customers["latest_order_date"]
    ]
    customers["repeat_customer"] = customers["order_count"].ge(2)
    return customers


def _add_contribution(customers: pd.DataFrame, population: pd.DataFrame) -> pd.DataFrame:
    totals = summarise_lines(population)
    if customers.empty:
        ordered = customers.copy()
    else:
        ordered = customers.sort_values(
            ["sales", "customer_id"],
            ascending=[False, True],
            na_position="last",
            kind="mergesort",
        ).reset_index(drop=True)
    ordered["sales_share"] = [_share(value, totals.sales_total) for value in ordered["sales"]] if len(ordered) else pd.Series(dtype="Float64")
    if len(ordered):
        ordered["sales_rank"] = ordered["sales"].rank(method="min", ascending=False)
        ordered["cumulative_sales_share"] = pd.Series(ordered["sales_share"], dtype="Float64").cumsum()
    else:
        ordered["sales_rank"] = pd.Series(dtype="Float64")
        ordered["cumulative_sales_share"] = pd.Series(dtype="Float64")
    if "profit" in ordered.columns:
        ordered["profit_share"] = (
            [profit_contribution_share(value, totals.profit_total) for value in ordered["profit"]]
            if len(ordered)
            else pd.Series(dtype="Float64")
        )
        ordered["profit_rank"] = ordered["profit"].rank(method="min", ascending=False) if len(ordered) else pd.Series(dtype="Float64")
    if "order_count" in ordered.columns and ordered["order_count"].notna().any():
        ordered["order_rank"] = ordered["order_count"].rank(method="min", ascending=False)
    return ordered.loc[:, _display_columns(ordered)].reset_index(drop=True)


def _eligible_lines(
    frame: pd.DataFrame,
    ambiguous_ids: set[str],
    single_map: dict[str, str],
) -> pd.DataFrame:
    if "order_id" not in frame.columns:
        return frame.loc[frame["customer_id"].notna()].copy()
    eligible = frame.copy()
    labels = _order_labels(eligible["order_id"])
    inherited = eligible["customer_id"].isna() & labels.isin(single_map)
    eligible.loc[inherited, "customer_id"] = labels.loc[inherited].map(single_map)
    keep = eligible["customer_id"].notna() & ~labels.isin(ambiguous_ids)
    return eligible.loc[keep].copy()


def _unidentified_lines(
    frame: pd.DataFrame,
    ambiguous_ids: set[str],
    single_map: dict[str, str],
) -> pd.DataFrame:
    missing = frame["customer_id"].isna()
    if "order_id" not in frame.columns:
        return frame.loc[missing].copy()
    labels = _order_labels(frame["order_id"])
    inherited = labels.isin(single_map)
    return frame.loc[missing & ~inherited & ~labels.isin(ambiguous_ids)].copy()


def _single_customer_map(frame: pd.DataFrame) -> dict[str, str]:
    """Map each unambiguous order id to its one non-missing customer id."""
    if "order_id" not in frame.columns:
        return {}
    named = frame.loc[frame["order_id"].notna(), ["order_id", "customer_id"]]
    if named.empty:
        return {}
    labeled = pd.DataFrame(
        {
            "order_id": named["order_id"].map(_as_label),
            "customer_id": named["customer_id"].map(_as_label),
        },
        index=named.index,
    )
    with_customer = labeled.loc[labeled["customer_id"].notna()]
    if with_customer.empty:
        return {}
    counts = with_customer.groupby("order_id", sort=False)["customer_id"].nunique()
    single_orders = counts.loc[counts.eq(1)].index
    if len(single_orders) == 0:
        return {}
    first = with_customer.drop_duplicates("order_id").set_index("order_id")["customer_id"]
    return first.loc[first.index.isin(single_orders)].to_dict()


def _order_labels(values: pd.Series) -> pd.Series:
    """Return order-id labels as strings, with missing values left as ``None``."""
    result = pd.Series(None, index=values.index, dtype=object)
    present = values.notna()
    if present.any():
        result.loc[present] = values.loc[present].astype(str)
    return result


def _as_label(value: object) -> str | None:
    if value is None or pd.isna(value):
        return None
    return str(value)


def _ambiguous_ids(frame: pd.DataFrame) -> set[str]:
    if "order_id" not in frame.columns:
        return set()
    named = frame.loc[frame["order_id"].notna(), ["order_id", "customer_id"]]
    if named.empty:
        return set()
    labeled = pd.DataFrame(
        {
            "order_id": named["order_id"].map(_as_label),
            "customer_id": named["customer_id"].map(_as_label),
        },
        index=named.index,
    )
    with_customer = labeled.loc[labeled["customer_id"].notna()]
    if with_customer.empty:
        return set()
    counts = with_customer.groupby("order_id", sort=False)["customer_id"].nunique()
    return set(counts.loc[counts.gt(1)].index.astype(str))


def _ambiguous_table(frame: pd.DataFrame, ambiguous_ids: set[str] | None = None) -> pd.DataFrame:
    columns = ["order_id", "customer_id", "line_count", "sales"]
    ids = _ambiguous_ids(frame) if ambiguous_ids is None else ambiguous_ids
    if not ids:
        return pd.DataFrame(columns=columns)
    labels = _order_labels(frame["order_id"])
    lines = frame.loc[labels.isin(ids)]
    named = lines.loc[lines["customer_id"].notna()]
    grouped = named.groupby(["order_id", "customer_id"], dropna=False, sort=False)
    table = grouped.size().rename("line_count").to_frame()
    table["sales"] = grouped["sales"].sum(min_count=1)
    table = table.reset_index().sort_values(["order_id", "customer_id"], kind="mergesort")
    return table.loc[:, columns].reset_index(drop=True)


def _customer_note(frame: pd.DataFrame, unidentified: pd.DataFrame, ambiguous: pd.DataFrame) -> str:
    notes = [
        "Customers are grouped by customer_id.",
        "Lines with no customer_id are excluded and are not treated as one customer.",
        "A line with no customer_id is kept on an order that names exactly one customer.",
        "An order with more than one customer_id is ambiguous. Its lines are excluded from every customer and are not assigned to one id.",
        "Order counts and average order value are calculated after lines are summed to one row per unambiguous order.",
    ]
    if "customer_name" in frame.columns:
        notes.append("A customer name is shown only when every recorded name for that id is the same.")
    if "order_id" not in frame.columns:
        notes.append("Order counts, average order value, and repeat behaviour need order_id. Lines were not treated as orders.")
    if len(unidentified) == 1:
        notes.append("1 line has no customer_id.")
    elif len(unidentified) > 1:
        notes.append(f"{len(unidentified)} lines have no customer_id.")
    ambiguous_count = int(ambiguous["order_id"].nunique()) if not ambiguous.empty else 0
    if ambiguous_count == 1:
        notes.append("1 order has more than one customer_id and was left unassigned.")
    elif ambiguous_count > 1:
        notes.append(f"{ambiguous_count} orders have more than one customer_id and were left unassigned.")
    totals = summarise_lines(frame)
    if totals.sales_total == 0:
        notes.append("Sales contribution is undefined because total sales are zero.")
    if "profit" in frame.columns and (contribution_note := profit_contribution_note(totals.profit_total)):
        notes.append(contribution_note)
    return " ".join(notes)


def _customer_columns(available: pd.DataFrame) -> list[str]:
    columns = ["customer_id"]
    if "customer_name" in available.columns:
        columns.extend(["customer_name", "name_conflict"])
    columns.append("sales")
    if "profit" in available.columns:
        columns.extend(["profit", "profit_margin"])
    if "quantity" in available.columns:
        columns.append("quantity")
    columns.extend(
        [
            "line_count",
            "order_count",
            "order_sales",
            "average_order_value",
            "first_order_date",
            "latest_order_date",
            "days_since_last_purchase",
            "repeat_customer",
        ]
    )
    return columns


def _display_columns(table: pd.DataFrame) -> list[str]:
    columns = _customer_columns(table)
    columns.extend(["sales_share", "sales_rank", "cumulative_sales_share"])
    if "profit_share" in table.columns:
        columns.extend(["profit_share", "profit_rank"])
    if "order_rank" in table.columns:
        columns.append("order_rank")
    return [name for name in columns if name in table.columns]


def _order_customer_columns(table: pd.DataFrame) -> list[str]:
    columns = ["customer_id", "order_count", "order_sales", "average_order_value", "repeat_customer"]
    return [name for name in columns if name in table.columns]


def _quintile_scores(values: pd.Series, *, higher_is_better: bool) -> tuple[pd.Series, str | None]:
    scores = pd.Series(pd.NA, index=values.index, dtype="Int64")
    observed = values.dropna()
    if len(observed) < 5:
        return scores, "fewer than five customers have a value"
    if int(observed.nunique(dropna=True)) < 2:
        return scores, "the values do not vary"
    ranked = observed.rank(method="average", ascending=higher_is_better, pct=True)
    binned = pd.cut(
        ranked,
        bins=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
        labels=[1, 2, 3, 4, 5],
        include_lowest=True,
    )
    scores.loc[ranked.index] = [int(value) for value in binned]
    return scores, None


def _score_reason(label: str, reason: str) -> str:
    if reason == "fewer than five customers have a value":
        return f"{label} scores were not assigned because fewer than five customers have a value."
    return f"{label} scores were not assigned because the values do not vary."


def _resolve_reference(frame: pd.DataFrame, reference_date: object | None) -> tuple[pd.Timestamp | None, str]:
    if reference_date is not None:
        return _explicit_reference(reference_date), "caller"
    dates = frame["order_date"].dropna()
    if dates.empty:
        return None, "unavailable"
    latest = pd.Timestamp(dates.max()).normalize()
    return latest + pd.DateOffset(days=1), "latest_order_date"


def _explicit_reference(reference_date: object) -> pd.Timestamp:
    try:
        stamp = pd.Timestamp(reference_date)
    except (TypeError, ValueError) as exc:
        raise AnalyticsDataError(
            "The reference date must be a naive calendar date.",
            code="invalid_input",
        ) from exc
    if pd.isna(stamp) or stamp.tzinfo is not None:
        raise AnalyticsDataError(
            "The reference date must be a naive calendar date.",
            code="invalid_input",
        )
    return stamp.normalize()


def _reference_note(reference: pd.Timestamp | None, source: str) -> str:
    if reference is None:
        return "No reference date was set because no order date is recorded."
    shown = reference.date().isoformat()
    if source == "caller":
        return f"The reference date is {shown}, supplied by the caller."
    return f"The reference date is {shown}, one day after the latest order date."


def _require_profit(frame: pd.DataFrame) -> pd.DataFrame:
    checked = _require_customer(frame)
    if "profit" not in checked.columns:
        raise AnalyticsDataError(
            "Profit rankings need a profit column. Profit was not calculated from other fields.",
            code="missing_field",
        )
    return checked


def _require_orders(frame: pd.DataFrame) -> pd.DataFrame:
    checked = _require_customer(frame)
    if "order_id" not in checked.columns:
        raise AnalyticsDataError(
            "Customer order metrics need order_id. A line was not counted as an order.",
            code="missing_field",
        )
    return checked


def _require_customer(frame: pd.DataFrame) -> pd.DataFrame:
    checked = validate_analytics_frame(frame)
    required = ("customer_id", "order_date", "sales")
    if any(name not in checked.columns for name in required):
        raise AnalyticsDataError(
            "Customer analytics needs customer_id, order_date, and sales.",
            code="missing_field",
        )
    return checked


def _positive_limit(limit: int) -> int:
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise AnalyticsDataError("The customer limit must be a positive integer.", code="invalid_input")
    return limit


def _share(value: object, total: float | None) -> object:
    if value is None or pd.isna(value) or total is None or total == 0:
        return pd.NA
    return float(value) / float(total)


def _series_total(values: pd.Series) -> float | None:
    observed = values.dropna()
    if observed.empty:
        return None
    return float(observed.sum())


def _observed_sum(frame: pd.DataFrame, column: str) -> float | None:
    if frame.empty or column not in frame.columns or not frame[column].notna().any():
        return None
    return float(frame[column].sum(min_count=1))


def _consistent_name(values: pd.Series) -> object:
    names = values.dropna().astype("string").drop_duplicates()
    if len(names) == 1:
        return names.iloc[0]
    return pd.NA


def _names_conflict(values: pd.Series) -> bool:
    return int(values.dropna().astype("string").nunique()) > 1


def _average_order_value(sales: object, count: object) -> object:
    if pd.isna(count) or int(count) == 0 or pd.isna(sales):
        return pd.NA
    return float(sales) / int(count)


def _days_since(latest: object, reference: pd.Timestamp | None) -> object:
    if reference is None or pd.isna(latest):
        return pd.NA
    return int((reference.normalize() - pd.Timestamp(latest).normalize()).days)
