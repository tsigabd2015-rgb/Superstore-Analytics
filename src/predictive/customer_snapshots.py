"""Customer orders and observation snapshots for purchase and value models.

An observation date splits history from the outcome. Features use orders
strictly before that date. Labels use orders from that date onward, inside
the horizon. A day cannot belong to both. Incomplete outcome windows are
counted and are not stored as a zero.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.predictive.exceptions import PredictiveDataError
from src.predictive.types import CustomerDataQuality, CustomerSnapshotConfiguration
from src.predictive.validation import checked_copy

METHODOLOGY = (
    "Each snapshot uses orders on or after the observation date minus the observation window "
    "and strictly before the observation date. The outcome uses orders from the observation date "
    "until, but not including, the observation date plus the horizon. Those windows do not share a day. "
    "A snapshot is labelled only when the outcome window ends on or before the last recorded order date. "
    "An incomplete outcome window is not treated as zero sales or as a non-purchase. "
    "Training for a later snapshot uses earlier snapshots whose outcome windows already ended. "
    "The latest labelled snapshot is the final holdout."
)

_ALWAYS_FEATURES = (
    "orders_in_window",
    "days_since_last_purchase",
    "average_days_between_orders",
    "median_days_between_orders",
    "purchase_frequency",
    "active_purchase_months",
    "historical_sales",
    "window_sales",
    "average_order_value",
    "median_order_value",
    "maximum_order_value",
    "tenure_days",
    "months_since_first_purchase",
    "observation_month",
)


@dataclass(frozen=True)
class CustomerSnapshotBuild:
    """Labelled snapshots and one unscored future snapshot date."""

    configuration: CustomerSnapshotConfiguration
    quality: CustomerDataQuality
    snapshots: pd.DataFrame
    future: pd.DataFrame
    feature_columns: tuple[str, ...]
    prediction_date: pd.Timestamp | None
    warnings: tuple[str, ...]


def build_customer_snapshots(
    frame: pd.DataFrame,
    *,
    observation_days: int = 180,
    horizon_days: int = 90,
    snapshot_frequency: str = "month",
    min_history_days: int = 0,
    min_prior_orders: int = 1,
    min_train_snapshots: int = 3,
    customer_ids: object | None = None,
) -> CustomerSnapshotBuild:
    """Build order-level snapshots without changing ``frame``.

    Args:
        frame: Canonical order lines.
        observation_days: Length of the feature window that ends at the
            observation date. The default is 180.
        horizon_days: Length of the later outcome window. The default is 90.
        snapshot_frequency: ``month`` is the supported frequency.
        min_history_days: The first prior order must fall at least this many
            days before the observation date. The default is 0, so one prior
            order is enough. The default is not raised to qualify a model.
        min_prior_orders: Orders required strictly before the observation date.
        min_train_snapshots: Earlier snapshot dates required before a later
            date can be used for validation. Stored for the model stage.
        customer_ids: Optional customers to model. ``None`` models every
            identified customer. Other customers remain in the identified count.

    Returns:
        Labelled rows, a future feature table, and data-quality counts.

    Raises:
        PredictiveDataError: The windows, frequency, or required customer
            fields cannot support a snapshot.
    """
    configuration = _configuration(
        observation_days,
        horizon_days,
        snapshot_frequency,
        min_history_days,
        min_prior_orders,
        min_train_snapshots,
    )
    checked = checked_copy(frame)
    _require_customer_fields(checked)
    wanted = _wanted_ids(customer_ids)
    orders, lines, quality_inputs = _prepare_orders(checked)
    return _snapshots(orders, lines, quality_inputs, configuration, wanted)


def _configuration(
    observation_days: int,
    horizon_days: int,
    snapshot_frequency: str,
    min_history_days: int,
    min_prior_orders: int,
    min_train_snapshots: int,
) -> CustomerSnapshotConfiguration:
    _positive("observation window", observation_days)
    _positive("prediction horizon", horizon_days)
    _non_negative("minimum history", min_history_days)
    _positive("minimum prior orders", min_prior_orders)
    _positive("minimum training snapshots", min_train_snapshots)
    if snapshot_frequency != "month":
        raise PredictiveDataError(
            "Customer snapshots currently support a monthly observation date.",
            code="invalid_input",
        )
    return CustomerSnapshotConfiguration(
        observation_days=observation_days,
        horizon_days=horizon_days,
        snapshot_frequency=snapshot_frequency,
        min_history_days=min_history_days,
        min_prior_orders=min_prior_orders,
        min_train_snapshots=min_train_snapshots,
    )


def _require_customer_fields(frame: pd.DataFrame) -> None:
    missing = [name for name in ("customer_id", "order_date", "sales") if name not in frame.columns]
    if missing:
        raise PredictiveDataError(
            "Customer models need " + ", ".join(missing) + ".",
            code="missing_field",
        )
    if not _has_identifier(frame["customer_id"]):
        raise PredictiveDataError("customer_id has no usable values.", code="missing_field")
    if not bool(frame["order_date"].notna().any()):
        raise PredictiveDataError("order_date has no usable values.", code="missing_field")
    if not _has_finite(frame["sales"]):
        raise PredictiveDataError("sales has no usable values.", code="missing_field")


def _prepare_orders(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    work = frame.copy()
    work["_customer"] = _identifiers(work["customer_id"])
    if "order_id" in work.columns:
        work["_order"] = _identifiers(work["order_id"])
        ambiguous = _ambiguous_orders(work)
    else:
        work["_order"] = pd.Series([f"line:{index}" for index in range(len(work))], index=work.index, dtype="string")
        ambiguous = set()
    singles = _single_customer_orders(work, ambiguous)
    inherited = work["_customer"].isna() & work["_order"].isin(singles)
    work.loc[inherited, "_customer"] = work.loc[inherited, "_order"].map(singles)
    ambiguous_mask = work["_order"].isin(ambiguous)
    missing_mask = work["_customer"].isna() & ~ambiguous_mask
    undated_mask = work["order_date"].isna() & work["_customer"].notna() & ~ambiguous_mask
    keep = work["_customer"].notna() & ~ambiguous_mask & work["order_date"].notna()
    eligible = work.loc[keep].copy()
    no_order = "order_id" in frame.columns
    if no_order:
        missing_order = eligible["_order"].isna()
        eligible.loc[missing_order, "_order"] = [f"line:{index}" for index in eligible.index[missing_order]]
    orders = _aggregate_orders(eligible, frame)
    lines = _line_table(eligible, frame)
    sales = pd.to_numeric(frame["sales"], errors="coerce")
    notes = [
        "Customers are grouped by customer_id.",
        "Lines with no customer_id are excluded and are not treated as one customer.",
        "A line with no customer_id stays on an order that names exactly one customer.",
        "An order with more than one customer_id is excluded from every customer.",
        "Order totals are the sum of the lines on that unambiguous order.",
        "Duplicate rows are counted and kept.",
        "An empty feature is missing. It is not filled with zero.",
        "A complete outcome window with no order has future sales of zero.",
    ]
    if "order_id" not in frame.columns:
        notes.append("order_id is absent. Each dated line with a customer id is its own order.")
    else:
        notes.append("A dated line with a customer id and no order id is its own order.")
    inputs = {
        "identified_customers": int(orders["customer_id"].nunique()) if not orders.empty else 0,
        "missing_customer_id_lines": int(missing_mask.sum()),
        "ambiguous_order_count": len(ambiguous),
        "ambiguous_line_count": int(ambiguous_mask.sum()),
        "excluded_line_count": int((~keep).sum()),
        "duplicate_row_count": int(frame.duplicated().sum()),
        "undated_line_count": int(undated_mask.sum()),
        "negative_sales_count": int((sales.notna() & (sales < 0)).sum()),
        "zero_sales_count": int((sales.notna() & (sales == 0)).sum()),
        "missing_sales_count": int(sales.isna().sum()),
        "customers_with_one_order": _order_count_customers(orders, 1),
        "customers_with_repeat_orders": _repeat_customers(orders),
        "profit_available": _has_finite(frame["profit"]) if "profit" in frame.columns else False,
        "quantity_available": _has_finite(frame["quantity"]) if "quantity" in frame.columns else False,
        "product_available": _product_available(frame),
        "discount_available": _has_finite(frame["discount"]) if "discount" in frame.columns else False,
        "category_available": _has_identifier(frame["category"]) if "category" in frame.columns else False,
        "notes": notes,
        "order_id_present": "order_id" in frame.columns,
    }
    if not inputs["profit_available"]:
        notes.append("Historical profit is omitted because profit has no usable values.")
    if not inputs["quantity_available"]:
        notes.append("Average quantity is omitted because quantity has no usable values.")
    if not inputs["product_available"]:
        notes.append("Product diversity is omitted because no product identifier is usable.")
    if not inputs["discount_available"]:
        notes.append("Discount features are omitted because discount has no usable values.")
    return orders, lines, inputs


def _aggregate_orders(eligible: pd.DataFrame, source: pd.DataFrame) -> pd.DataFrame:
    columns = ["customer_id", "order_date", "sales"]
    if "profit" in source.columns:
        columns.append("profit")
    if "quantity" in source.columns:
        columns.append("quantity")
    if eligible.empty:
        return pd.DataFrame(columns=columns)
    grouped = eligible.groupby("_order", sort=False, dropna=False)
    orders = pd.DataFrame(
        {
            "customer_id": grouped["_customer"].agg(_first_text),
            "order_date": grouped["order_date"].min(),
            "sales": grouped["sales"].sum(min_count=1),
        }
    )
    if "profit" in source.columns:
        orders["profit"] = grouped["profit"].sum(min_count=1)
    if "quantity" in source.columns:
        orders["quantity"] = grouped["quantity"].sum(min_count=1)
    orders = orders.dropna(subset=["customer_id", "order_date"]).reset_index(drop=True)
    orders["order_date"] = pd.to_datetime(orders["order_date"]).dt.normalize()
    return orders.loc[:, columns]


def _line_table(eligible: pd.DataFrame, source: pd.DataFrame) -> pd.DataFrame:
    if eligible.empty:
        return pd.DataFrame(columns=["customer_id", "order_date"])
    order_dates = eligible.groupby("_order", sort=False)["order_date"].transform("min")
    lines = pd.DataFrame(
        {
            "customer_id": eligible["_customer"].astype("string"),
            "order_date": pd.to_datetime(order_dates).dt.normalize(),
        }
    )
    if "product_id" in source.columns or "product_name" in source.columns:
        lines["product"] = _product_key(eligible, source)
    if "category" in source.columns:
        lines["category"] = _identifiers(eligible["category"])
    if "discount" in source.columns:
        lines["discount"] = pd.to_numeric(eligible["discount"], errors="coerce")
    return lines.reset_index(drop=True)


def _snapshots(
    orders: pd.DataFrame,
    lines: pd.DataFrame,
    inputs: dict[str, object],
    configuration: CustomerSnapshotConfiguration,
    wanted: set[str] | None,
) -> CustomerSnapshotBuild:
    features = _feature_columns(inputs)
    empty = _empty_frame(features)
    if orders.empty:
        quality = _quality(
            inputs,
            configuration,
            modelled=0,
            labelled_customers=0,
            scored_customers=0,
            labelled_rows=0,
            incomplete=0,
        )
        return CustomerSnapshotBuild(configuration, quality, empty, empty, features, None, ())
    data_end = pd.Timestamp(orders["order_date"].max())
    data_start = pd.Timestamp(orders["order_date"].min())
    complete, incomplete_dates = _month_starts(data_start, data_end, configuration.horizon_days)
    prediction_date = _next_month(data_end)
    histories = _histories(orders, lines, inputs)
    if wanted is not None:
        histories = [item for item in histories if item.customer_id in wanted]
    rows: list[dict[str, object]] = []
    future_rows: list[dict[str, object]] = []
    incomplete = 0
    labelled_customers: set[str] = set()
    if wanted is not None:
        inputs["notes"].append(
            "The customer subset limits who is modelled. Identified-customer and order counts still describe the full table."
        )
    for history in histories:
        for stamp in complete:
            row = _row(history, stamp, configuration, label=True)
            if row is None:
                continue
            rows.append(row)
            labelled_customers.add(history.customer_id)
        for stamp in incomplete_dates:
            if _eligible_history(history, stamp, configuration):
                incomplete += 1
        future_row = _row(history, prediction_date, configuration, label=False)
        if future_row is not None:
            future_rows.append(future_row)
    snapshots = _frame_from_rows(rows, features, labelled=True)
    future = _frame_from_rows(future_rows, features, labelled=False)
    scored_customers = labelled_customers | {str(row["customer_id"]) for row in future_rows}
    quality = _quality(
        inputs,
        configuration,
        modelled=len(histories),
        labelled_customers=len(labelled_customers),
        scored_customers=len(scored_customers),
        labelled_rows=len(snapshots),
        incomplete=incomplete,
    )
    return CustomerSnapshotBuild(
        configuration=configuration,
        quality=quality,
        snapshots=snapshots,
        future=future,
        feature_columns=features,
        prediction_date=prediction_date,
        warnings=(),
    )


@dataclass
class _History:
    customer_id: str
    order_dates: np.ndarray
    sales: np.ndarray
    profit: np.ndarray | None
    quantity: np.ndarray | None
    line_dates: np.ndarray
    products: np.ndarray | None
    categories: np.ndarray | None
    discounts: np.ndarray | None


def _histories(orders: pd.DataFrame, lines: pd.DataFrame, inputs: dict[str, object]) -> list[_History]:
    line_groups = {str(key): value for key, value in lines.groupby("customer_id", sort=False)} if not lines.empty else {}
    histories: list[_History] = []
    for customer_id, group in orders.groupby("customer_id", sort=False):
        ordered = group.sort_values("order_date", kind="mergesort")
        label = str(customer_id)
        customer_lines = line_groups.get(label)
        if customer_lines is not None:
            customer_lines = customer_lines.sort_values(["order_date", "customer_id"], kind="mergesort")
        line_dates = (
            customer_lines["order_date"].to_numpy(dtype="datetime64[ns]")
            if customer_lines is not None
            else np.array([], dtype="datetime64[ns]")
        )
        histories.append(
            _History(
                customer_id=label,
                order_dates=ordered["order_date"].to_numpy(dtype="datetime64[ns]"),
                sales=pd.to_numeric(ordered["sales"], errors="coerce").to_numpy(dtype=float),
                profit=_optional_numbers(ordered, "profit", bool(inputs["profit_available"])),
                quantity=_optional_numbers(ordered, "quantity", bool(inputs["quantity_available"])),
                line_dates=line_dates,
                products=_optional_text(customer_lines, "product", bool(inputs["product_available"])),
                categories=_optional_text(customer_lines, "category", bool(inputs["category_available"])),
                discounts=_optional_line_numbers(customer_lines, "discount", bool(inputs["discount_available"])),
            )
        )
    return histories


def _row(
    history: _History,
    stamp: pd.Timestamp,
    configuration: CustomerSnapshotConfiguration,
    *,
    label: bool,
) -> dict[str, object] | None:
    if not _eligible_history(history, stamp, configuration):
        return None
    observation = np.datetime64(stamp.to_datetime64(), "ns")
    window_start = observation - np.timedelta64(configuration.observation_days, "D")
    outcome_end = observation + np.timedelta64(configuration.horizon_days, "D")
    prior_end = int(np.searchsorted(history.order_dates, observation, side="left"))
    window_start_index = int(np.searchsorted(history.order_dates, window_start, side="left"))
    prior_dates = history.order_dates[:prior_end]
    window_index = slice(window_start_index, prior_end)
    window_dates = history.order_dates[window_index]
    orders_in_window = int(window_dates.size)
    gaps = _gaps(prior_dates)
    last_purchase = history.order_dates[prior_end - 1]
    first_purchase = history.order_dates[0]
    row: dict[str, object] = {
        "customer_id": history.customer_id,
        "observation_date": stamp,
        "orders_in_window": orders_in_window,
        "days_since_last_purchase": _day_gap(last_purchase, observation),
        "average_days_between_orders": float(np.mean(gaps)) if gaps.size else np.nan,
        "median_days_between_orders": float(np.median(gaps)) if gaps.size else np.nan,
        "purchase_frequency": orders_in_window / configuration.observation_days,
        "active_purchase_months": _active_months(window_dates),
        "historical_sales": _sum_or_zero(history.sales[:prior_end]),
        "window_sales": _sum_or_zero(history.sales[window_index]),
        "average_order_value": _mean_or_missing(history.sales[window_index]),
        "median_order_value": _median_or_missing(history.sales[window_index]),
        "maximum_order_value": _max_or_missing(history.sales[window_index]),
        "tenure_days": _day_gap(first_purchase, observation),
        "months_since_first_purchase": _calendar_months(first_purchase, observation),
        "observation_month": int(stamp.month),
    }
    if history.profit is not None:
        row["historical_profit"] = _sum_or_zero(history.profit[:prior_end])
        row["window_profit"] = _sum_or_zero(history.profit[window_index])
    if history.quantity is not None:
        row["average_quantity"] = _mean_or_missing(history.quantity[window_index])
    _add_line_features(row, history, window_start, observation, orders_in_window)
    if label:
        outcome_end_index = int(np.searchsorted(history.order_dates, outcome_end, side="left"))
        outcome = slice(prior_end, outcome_end_index)
        outcome_sales = history.sales[outcome]
        row["purchased"] = int(outcome_end_index > prior_end)
        row["future_sales"] = _sum_or_zero(outcome_sales) if outcome_sales.size else 0.0
    return row


def _add_line_features(
    row: dict[str, object],
    history: _History,
    window_start: np.datetime64,
    observation: np.datetime64,
    orders_in_window: int,
) -> None:
    if history.line_dates.size:
        start = int(np.searchsorted(history.line_dates, window_start, side="left"))
        stop = int(np.searchsorted(history.line_dates, observation, side="left"))
    else:
        start, stop = 0, 0
    if history.products is not None:
        distinct = _distinct_count(history.products[start:stop])
        row["distinct_products"] = distinct
        row["product_diversity"] = (
            distinct / orders_in_window if orders_in_window and np.isfinite(distinct) else np.nan
        )
    if history.categories is not None:
        row["distinct_categories"] = _distinct_count(history.categories[start:stop])
    if history.discounts is not None:
        discounts = history.discounts[start:stop]
        finite = discounts[np.isfinite(discounts)] if discounts.size else discounts
        if finite.size == 0:
            row["average_discount"] = np.nan
            row["discount_frequency"] = np.nan
        else:
            row["average_discount"] = float(np.mean(finite))
            row["discount_frequency"] = float(np.mean(finite > 0))


def _eligible_history(history: _History, stamp: pd.Timestamp, configuration: CustomerSnapshotConfiguration) -> bool:
    observation = np.datetime64(stamp.to_datetime64(), "ns")
    prior_end = int(np.searchsorted(history.order_dates, observation, side="left"))
    if prior_end < configuration.min_prior_orders:
        return False
    limit = observation - np.timedelta64(configuration.min_history_days, "D")
    return bool(history.order_dates[0] <= limit)


def _feature_columns(inputs: dict[str, object]) -> tuple[str, ...]:
    columns = list(_ALWAYS_FEATURES)
    if inputs["profit_available"]:
        columns.extend(["historical_profit", "window_profit"])
    if inputs["quantity_available"]:
        columns.append("average_quantity")
    if inputs["product_available"]:
        columns.extend(["distinct_products", "product_diversity"])
    if inputs["category_available"]:
        columns.append("distinct_categories")
    if inputs["discount_available"]:
        columns.extend(["average_discount", "discount_frequency"])
    return tuple(columns)


def _quality(
    inputs: dict[str, object],
    configuration: CustomerSnapshotConfiguration,
    *,
    modelled: int,
    labelled_customers: int,
    scored_customers: int,
    labelled_rows: int,
    incomplete: int,
) -> CustomerDataQuality:
    identified = int(inputs["identified_customers"])
    insufficient = max(modelled - scored_customers, 0)
    notes = list(inputs["notes"])
    notes.append(
        f"The observation window is {configuration.observation_days} days and the outcome window is {configuration.horizon_days} days."
    )
    notes.append(
        "Minimum history is "
        f"{configuration.min_history_days} days and at least {configuration.min_prior_orders} prior order. "
        "Meeting that minimum does not make a prediction accurate."
    )
    if configuration.min_prior_orders == 1:
        notes[-1] = (
            f"Minimum history is {configuration.min_history_days} days and at least 1 prior order. "
            "Meeting that minimum does not make a prediction accurate."
        )
    return CustomerDataQuality(
        identified_customers=identified,
        modelled_customers=modelled,
        customers_with_labelled_snapshots=labelled_customers,
        customers_with_insufficient_history=insufficient,
        missing_customer_id_lines=int(inputs["missing_customer_id_lines"]),
        ambiguous_order_count=int(inputs["ambiguous_order_count"]),
        ambiguous_line_count=int(inputs["ambiguous_line_count"]),
        excluded_line_count=int(inputs["excluded_line_count"]),
        duplicate_row_count=int(inputs["duplicate_row_count"]),
        undated_line_count=int(inputs["undated_line_count"]),
        negative_sales_count=int(inputs["negative_sales_count"]),
        zero_sales_count=int(inputs["zero_sales_count"]),
        missing_sales_count=int(inputs["missing_sales_count"]),
        customers_with_one_order=int(inputs["customers_with_one_order"]),
        customers_with_repeat_orders=int(inputs["customers_with_repeat_orders"]),
        labelled_snapshot_count=labelled_rows,
        incomplete_snapshot_count=incomplete,
        profit_available=bool(inputs["profit_available"]),
        quantity_available=bool(inputs["quantity_available"]),
        product_available=bool(inputs["product_available"]),
        discount_available=bool(inputs["discount_available"]),
        category_available=bool(inputs["category_available"]),
        notes=tuple(notes),
    )


def _month_starts(
    first_order: pd.Timestamp,
    data_end: pd.Timestamp,
    horizon_days: int,
) -> tuple[list[pd.Timestamp], list[pd.Timestamp]]:
    cursor = _next_month(first_order)
    complete: list[pd.Timestamp] = []
    incomplete: list[pd.Timestamp] = []
    last_month = pd.Timestamp(year=data_end.year, month=data_end.month, day=1)
    while cursor <= last_month:
        covered = data_end.normalize() >= cursor + pd.offsets.DateOffset(days=horizon_days - 1)
        if covered:
            complete.append(cursor)
        else:
            incomplete.append(cursor)
        cursor = _next_month(cursor)
    return complete, incomplete


def _next_month(stamp: pd.Timestamp) -> pd.Timestamp:
    normalized = pd.Timestamp(stamp).normalize()
    month = normalized.month + 1
    year = normalized.year
    if month == 13:
        month = 1
        year += 1
    return pd.Timestamp(year=year, month=month, day=1)


def _ambiguous_orders(frame: pd.DataFrame) -> set[str]:
    named = frame.loc[frame["_order"].notna(), ["_order", "_customer"]]
    if named.empty:
        return set()
    counts = named.groupby("_order", sort=False)["_customer"].nunique(dropna=True)
    return {str(order) for order, count in counts.items() if int(count) > 1}


def _single_customer_orders(frame: pd.DataFrame, ambiguous: set[str]) -> dict[str, str]:
    named = frame.loc[frame["_order"].notna() & ~frame["_order"].isin(ambiguous), ["_order", "_customer"]]
    mapping: dict[str, str] = {}
    for order, values in named.groupby("_order", sort=False)["_customer"]:
        distinct = [value for value in values.dropna().unique().tolist() if value is not pd.NA]
        if len(distinct) == 1:
            mapping[str(order)] = str(distinct[0])
    return mapping


def _product_key(frame: pd.DataFrame, source: pd.DataFrame) -> pd.Series:
    if "product_id" in source.columns:
        product = _identifiers(frame["product_id"])
        if "product_name" in source.columns:
            product = product.fillna(_identifiers(frame["product_name"]))
        return product
    return _identifiers(frame["product_name"])


def _product_available(frame: pd.DataFrame) -> bool:
    if "product_id" in frame.columns and _has_identifier(frame["product_id"]):
        return True
    return "product_name" in frame.columns and _has_identifier(frame["product_name"])


def _order_count_customers(orders: pd.DataFrame, count: int) -> int:
    if orders.empty:
        return 0
    sizes = orders.groupby("customer_id", sort=False).size()
    return int((sizes == count).sum())


def _repeat_customers(orders: pd.DataFrame) -> int:
    if orders.empty:
        return 0
    sizes = orders.groupby("customer_id", sort=False).size()
    return int((sizes >= 2).sum())


def _optional_numbers(frame: pd.DataFrame, column: str, available: bool) -> np.ndarray | None:
    if not available or column not in frame.columns:
        return None
    return pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=float)


def _optional_text(frame: pd.DataFrame | None, column: str, available: bool) -> np.ndarray | None:
    if not available or frame is None or column not in frame.columns:
        return None
    return frame[column].astype("object").to_numpy()


def _optional_line_numbers(frame: pd.DataFrame | None, column: str, available: bool) -> np.ndarray | None:
    if not available or frame is None or column not in frame.columns:
        return None
    return pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=float)


def _frame_from_rows(rows: list[dict[str, object]], features: tuple[str, ...], *, labelled: bool) -> pd.DataFrame:
    columns = ["customer_id", "observation_date", *features]
    if labelled:
        columns.extend(["purchased", "future_sales"])
    if not rows:
        return _empty_frame(features, labelled=labelled)
    table = pd.DataFrame(rows).loc[:, columns]
    table = table.sort_values(["observation_date", "customer_id"], kind="mergesort").reset_index(drop=True)
    return table


def _empty_frame(features: tuple[str, ...], *, labelled: bool = True) -> pd.DataFrame:
    columns = ["customer_id", "observation_date", *features]
    if labelled:
        columns.extend(["purchased", "future_sales"])
    return pd.DataFrame(columns=columns)


def _identifiers(series: pd.Series) -> pd.Series:
    text = series.astype("string").str.strip()
    return text.mask(text.isna() | text.eq(""))


def _first_text(values: pd.Series) -> str | None:
    cleaned = [str(value) for value in values.dropna().tolist() if str(value).strip()]
    if not cleaned:
        return None
    return cleaned[0]


def _wanted_ids(customer_ids: object | None) -> set[str] | None:
    if customer_ids is None:
        return None
    return {str(value).strip() for value in customer_ids if str(value).strip()}


def _gaps(dates: np.ndarray) -> np.ndarray:
    if dates.size < 2:
        return np.array([], dtype=float)
    return np.diff(dates).astype("timedelta64[D]").astype(float)


def _day_gap(start: np.datetime64, stop: np.datetime64) -> int:
    return int((stop - start) / np.timedelta64(1, "D"))


def _calendar_months(start: np.datetime64, stop: np.datetime64) -> int:
    return int(np.datetime64(stop, "M").astype(np.int64) - np.datetime64(start, "M").astype(np.int64))


def _active_months(dates: np.ndarray) -> int:
    if dates.size == 0:
        return 0
    return int(np.unique(dates.astype("datetime64[M]")).size)


def _distinct_count(values: np.ndarray) -> float:
    if values.size == 0:
        return 0.0
    cleaned = [str(value).strip() for value in values if not _missing_text(value)]
    if not cleaned and values.size:
        return np.nan
    return float(len(set(cleaned)))


def _missing_text(value: object) -> bool:
    if value is None or value is pd.NA:
        return True
    try:
        if pd.isna(value):
            return True
    except TypeError:
        return False
    return str(value).strip() == ""


def _sum_or_zero(values: np.ndarray) -> float:
    if values.size == 0:
        return 0.0
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return np.nan
    return float(finite.sum())


def _mean_or_missing(values: np.ndarray) -> float:
    if values.size == 0:
        return np.nan
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return np.nan
    return float(np.mean(finite))


def _median_or_missing(values: np.ndarray) -> float:
    if values.size == 0:
        return np.nan
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return np.nan
    return float(np.median(finite))


def _max_or_missing(values: np.ndarray) -> float:
    if values.size == 0:
        return np.nan
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return np.nan
    return float(np.max(finite))


def _has_finite(series: pd.Series) -> bool:
    values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    return bool(np.isfinite(values).any())


def _has_identifier(series: pd.Series) -> bool:
    return bool(_identifiers(series).notna().any())


def _positive(label: str, value: int) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise PredictiveDataError(f"The {label} must be a positive integer.", code="invalid_input")


def _non_negative(label: str, value: int) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise PredictiveDataError(f"The {label} must be zero or a positive integer.", code="invalid_input")
