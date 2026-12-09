"""Discount analytics for any canonical order-line table.

One row is one order line. A recorded discount is accepted when it is finite
and greater than or equal to zero. Values are not rescaled, so 10 stays 10
and is not read as 0.10. A rate above 1 is outside the default bands.

The default bands use those recorded numbers:

- No Discount: exactly 0
- Low: greater than 0 and at most 0.20
- Moderate: greater than 0.20 and at most 0.40
- High: greater than 0.40 and at most 0.60
- Very High: greater than 0.60 and at most 1

Missing discounts stay missing. They are not treated as zero. Negative and
non-finite discounts are invalid, are not placed in a band, and are not used
as zero. Profit is the recorded profit column. It is not calculated from cost.
Aggregate margin is total profit divided by total sales. Grouped figures
describe the lines; they do not show that a discount caused the profit.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import pandas as pd

from src.analytics.aggregates import grouped_profit_margin, profit_contribution_note, profit_contribution_share, summarise_lines
from src.analytics.input import AnalyticsDataError, validate_analytics_frame

_CAUSAL_NOTE = "These figures describe the recorded lines. They do not show that discount caused the profit."


@dataclass(frozen=True)
class DiscountBand:
    """A numeric discount interval.

    ``lower == upper`` matches that value exactly. Otherwise the interval is
    greater than ``lower`` and, when ``upper`` is set, at most ``upper``.
    ``upper`` of ``None`` means no upper bound.
    """

    name: str
    lower: float
    upper: float | None


DEFAULT_DISCOUNT_BANDS: tuple[DiscountBand, ...] = (
    DiscountBand("No Discount", 0.0, 0.0),
    DiscountBand("Low", 0.0, 0.20),
    DiscountBand("Moderate", 0.20, 0.40),
    DiscountBand("High", 0.40, 0.60),
    DiscountBand("Very High", 0.60, 1.0),
)


@dataclass(frozen=True)
class DiscountOverview:
    """Headline discount figures. Unavailable measures are ``None``."""

    sales_total: float | None
    profit_total: float | None
    profit_margin: float | None
    average_discount: float | None
    median_discount: float | None
    discounted_line_count: int
    discounted_line_share: float | None
    discounted_order_count: int | None
    line_count: int
    zero_discount_line_count: int
    missing_discount_count: int
    invalid_discount_count: int
    note: str | None
    margin_note: str | None = None


@dataclass(frozen=True)
class DiscountTable:
    """A discount grouping, with missing and invalid lines kept aside."""

    table: pd.DataFrame
    grouping: tuple[str, ...]
    note: str | None
    missing_line_count: int
    missing_sales: float | None
    invalid_line_count: int
    invalid_sales: float | None
    unlabeled_line_count: int
    unlabeled_sales: float | None
    split_order_count: int


@dataclass(frozen=True)
class DiscountProfitability:
    """Discount bands split by the sign of aggregate profit."""

    bands: pd.DataFrame
    positive_bands: pd.DataFrame
    negative_bands: pd.DataFrame
    note: str | None


def discount_band_for(value: object, bands: tuple[DiscountBand, ...] = DEFAULT_DISCOUNT_BANDS) -> str | None:
    """Return the band name for one recorded discount.

    Args:
        value: A discount value. Missing, negative, and non-finite values have
            no band.
        bands: Intervals to apply. The default bands are numeric thresholds.

    Returns:
        The band name, or ``None`` when the value is missing, invalid, or
        outside the supplied intervals.
    """
    checked = _validate_bands(bands)
    if value is None or pd.isna(value):
        return None
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    if not _is_accepted_discount(number):
        return None
    for band in checked:
        if _contains(band, number):
            return band.name
    return None


def discount_overview(frame: pd.DataFrame) -> DiscountOverview:
    """Return dataset totals and how many lines and orders carry a discount.

    The average and median use accepted discounts only, including explicit
    zeros. Missing and invalid discounts are excluded from those statistics.
    A line is discounted when its accepted discount is greater than zero.
    Orders with no order id are excluded from the order count.

    Args:
        frame: Canonical order lines. The object is not modified.

    Returns:
        Headline discount figures.

    Raises:
        AnalyticsDataError: ``discount`` or ``sales`` is missing, or a present
            canonical column has the wrong type.
    """
    checked = _require_discount(frame)
    totals = summarise_lines(checked)
    valid = _valid_discounts(checked["discount"])
    missing = checked["discount"].isna()
    invalid = ~checked["discount"].isna() & ~_accepted_mask(checked["discount"])
    discounted = valid & checked["discount"].gt(0)
    zero = valid & checked["discount"].eq(0)
    line_count = len(checked)
    share = discounted.sum() / line_count if line_count else None
    order_count = _discounted_orders(checked, discounted)
    notes = [
        "Accepted discounts are finite and at least 0. Values are not rescaled, so a recorded 0.15 and a recorded 15 stay different. The default bands stop at 100%.",
        "Missing discounts are excluded from averages and are not treated as zero.",
        "Negative and non-finite discounts are invalid and are not treated as zero.",
        _CAUSAL_NOTE,
    ]
    if "order_id" not in checked.columns:
        notes.append("Unique discounted orders need order_id. Lines were not counted as orders.")
    if "profit" not in checked.columns:
        notes.append("Profit is unavailable, so margin was not calculated from other fields.")
    margin = totals.profit_margin
    if totals.margin_note and "profit" in checked.columns:
        notes.append(totals.margin_note)
    return DiscountOverview(
        sales_total=totals.sales_total,
        profit_total=totals.profit_total,
        profit_margin=margin,
        average_discount=_average(checked.loc[valid, "discount"]),
        median_discount=_median(checked.loc[valid, "discount"]),
        discounted_line_count=int(discounted.sum()),
        discounted_line_share=None if share is None else float(share),
        discounted_order_count=order_count,
        line_count=line_count,
        zero_discount_line_count=int(zero.sum()),
        missing_discount_count=int(missing.sum()),
        invalid_discount_count=int(invalid.sum()),
        note=" ".join(notes),
        margin_note=totals.margin_note if "profit" in checked.columns else None,
    )


def discount_distribution(frame: pd.DataFrame) -> DiscountTable:
    """Return line counts and sales for each accepted discount value.

    Zero is its own value. Missing and invalid discounts are counted beside
    the table and are not given a discount value.

    Args:
        frame: Canonical order lines. The object is not modified.

    Returns:
        One row per observed accepted discount.
    """
    checked = _require_discount(frame)
    work = _classified(checked, DEFAULT_DISCOUNT_BANDS)
    valid = work.loc[work["_status"].eq("valid")].copy()
    table, split_count = _aggregate(valid, ("discount",), checked)
    table = _add_shares(table, ("discount",), checked)
    note = "Each row is one accepted discount value. Zero is separate from missing discounts. " + _CAUSAL_NOTE
    return _table_result(table, ("discount",), note, work, split_count, unlabeled=work.iloc[0:0])


def discount_band_performance(
    frame: pd.DataFrame,
    bands: tuple[DiscountBand, ...] = DEFAULT_DISCOUNT_BANDS,
) -> DiscountTable:
    """Return sales, profit, margin, and orders for each discount band.

    Args:
        frame: Canonical order lines. The object is not modified.
        bands: Band definitions. The defaults are the documented numeric thresholds.

    Returns:
        One row per band that contains an accepted discount, in band order.
        Accepted values that match no band are reported as ``Unbanded``.

    Raises:
        AnalyticsDataError: The band definitions overlap or are incomplete.
    """
    checked_bands = _validate_bands(bands)
    checked = _require_discount(frame)
    work = _classified(checked, checked_bands)
    valid = work.loc[work["_status"].eq("valid")].copy()
    table, split_count = _aggregate(valid, ("discount_band",), checked)
    table = _ordered_bands(table, checked_bands)
    table = _add_shares(table, ("discount_band",), checked)
    note = _band_note(checked_bands) + " " + _CAUSAL_NOTE
    if (valid["_band"].eq("Unbanded")).any():
        note += " Accepted discounts that match no band are reported as Unbanded."
    return _table_result(table, ("discount_band",), note, work, split_count, unlabeled=work.iloc[0:0])


def discount_profitability(
    frame: pd.DataFrame,
    bands: tuple[DiscountBand, ...] = DEFAULT_DISCOUNT_BANDS,
) -> DiscountProfitability:
    """Return discount bands with positive and negative aggregate profit.

    Args:
        frame: Canonical order lines. The object is not modified.
        bands: Band definitions.

    Returns:
        The band table plus the bands whose total profit is above or below zero.

    Raises:
        AnalyticsDataError: The profit column is absent.
    """
    checked = _require_profit(frame)
    result = discount_band_performance(checked, bands)
    bands_table = result.table
    positive = bands_table.loc[bands_table["profit"].notna() & bands_table["profit"].gt(0)].reset_index(drop=True)
    negative = bands_table.loc[bands_table["profit"].notna() & bands_table["profit"].lt(0)].reset_index(drop=True)
    note = " ".join(
        part
        for part in (
            result.note,
            "A band is negative when its total recorded profit is below zero.",
            "Profit was not calculated from cost.",
        )
        if part
    )
    return DiscountProfitability(bands_table, positive, negative, note)


def discount_by_category(
    frame: pd.DataFrame,
    bands: tuple[DiscountBand, ...] = DEFAULT_DISCOUNT_BANDS,
) -> DiscountTable:
    """Return discount bands within each recorded product category.

    Args:
        frame: Canonical order lines. The object is not modified.
        bands: Band definitions.

    Returns:
        One row per category and band. Lines with no category are unlabeled.
        When ``category`` is absent, the table is empty and the note says so.
    """
    return _by_dimension(frame, "category", bands, include_band=True)


def discount_by_region(
    frame: pd.DataFrame,
    bands: tuple[DiscountBand, ...] = DEFAULT_DISCOUNT_BANDS,
) -> DiscountTable:
    """Return discount statistics for each recorded region.

    Args:
        frame: Canonical order lines. The object is not modified.
        bands: Retained for a consistent call signature. Region rows summarise
            every line in the region; band membership is not a grouping key.

    Returns:
        One row per region. Lines with no region are unlabeled. When
        ``region`` is absent, the table is empty and the note says so.
    """
    del bands
    return _by_dimension(frame, "region", DEFAULT_DISCOUNT_BANDS, include_band=False)


def discount_by_customer_segment(
    frame: pd.DataFrame,
    bands: tuple[DiscountBand, ...] = DEFAULT_DISCOUNT_BANDS,
) -> DiscountTable:
    """Return discount statistics for each recorded customer segment.

    The canonical field is ``segment``. No segment name is created when that
    column is absent or a line has no segment.

    Args:
        frame: Canonical order lines. The object is not modified.
        bands: Retained for a consistent call signature. Segment rows
            summarise every line in the segment.

    Returns:
        One row per segment, or an empty table with an explanatory note.
    """
    del bands
    return _by_dimension(frame, "segment", DEFAULT_DISCOUNT_BANDS, include_band=False)


def discount_by_product(
    frame: pd.DataFrame,
    bands: tuple[DiscountBand, ...] = DEFAULT_DISCOUNT_BANDS,
) -> DiscountTable:
    """Return discount, sales, and profit for each recorded product.

    Products are grouped by ``product_id`` when that column exists, otherwise
    by ``product_name``. A product name is attached to an id only when every
    recorded name for that id is the same. Lines with no product key are
    excluded and are not given a product name. Average discount is the
    unweighted mean of accepted line discounts, including explicit zeros.
    Discounted sales are the sales on lines whose accepted discount is
    greater than zero. An order is counted only when every included line
    shares the product key.

    Args:
        frame: Canonical order lines. The object is not modified.
        bands: Retained for a consistent call signature. Product rows
            summarise every line for the product.

    Returns:
        One row per product, or an empty table when no product key exists.
    """
    del bands
    checked = _require_discount(frame)
    if "product_id" in checked.columns:
        key = "product_id"
    elif "product_name" in checked.columns:
        key = "product_name"
    else:
        return DiscountTable(
            pd.DataFrame(),
            ("product_id",),
            "Product discount analysis needs product_id or product_name. No product labels were created.",
            0,
            None,
            0,
            None,
            0,
            None,
            0,
        )
    result = _by_dimension(checked, key, DEFAULT_DISCOUNT_BANDS, include_band=False)
    if key != "product_id" or "product_name" not in checked.columns or result.table.empty:
        return result
    identified = checked.loc[checked["product_id"].notna()]
    names = identified.groupby("product_id", dropna=False, sort=False)["product_name"].agg(_consistent_name)
    conflicts = identified.groupby("product_id", dropna=False, sort=False)["product_name"].agg(_names_conflict)
    table = result.table.merge(names.rename("product_name"), left_on="product_id", right_index=True, how="left")
    table = table.merge(conflicts.rename("name_conflict"), left_on="product_id", right_index=True, how="left")
    table["name_conflict"] = table["name_conflict"].fillna(False).astype(bool)
    ordered = ["product_id", "product_name", "name_conflict", *[column for column in table.columns if column not in {"product_id", "product_name", "name_conflict"}]]
    conflict_count = int(table["name_conflict"].sum())
    note = result.note or ""
    if conflict_count == 1:
        note = f"{note} 1 product id has more than one product name.".strip()
    elif conflict_count > 1:
        note = f"{note} {conflict_count} product ids have more than one product name.".strip()
    return DiscountTable(
        table.loc[:, ordered].reset_index(drop=True),
        result.grouping,
        note,
        result.missing_line_count,
        result.missing_sales,
        result.invalid_line_count,
        result.invalid_sales,
        result.unlabeled_line_count,
        result.unlabeled_sales,
        result.split_order_count,
    )


def _by_dimension(
    frame: pd.DataFrame,
    dimension: str,
    bands: tuple[DiscountBand, ...],
    *,
    include_band: bool,
) -> DiscountTable:
    checked = _require_discount(frame)
    label = {
        "category": "Category",
        "region": "Region",
        "segment": "Segment",
        "product_id": "Product",
        "product_name": "Product",
    }[dimension]
    if dimension not in checked.columns:
        empty = pd.DataFrame()
        note = f"{label} is unavailable. No {dimension} labels were created."
        return DiscountTable(empty, (dimension,), note, 0, None, 0, None, 0, None, 0)
    checked_bands = _validate_bands(bands)
    work = _classified(checked, checked_bands)
    if include_band:
        scoped = work.loc[work["_status"].eq("valid") & work[dimension].notna()].copy()
        keys = (dimension, "discount_band")
        note = (
            f"Discount levels are grouped by {dimension} and discount band. "
            f"Lines with no {dimension} are unlabeled and are not given a {dimension} name. "
            + _CAUSAL_NOTE
        )
    else:
        scoped = work.loc[work[dimension].notna()].copy()
        keys = (dimension,)
        note = (
            f"Rows are grouped by {dimension}. Average and median discount use accepted discounts only. "
            f"Lines with no {dimension} are unlabeled and are not given a {dimension} name. "
            + _CAUSAL_NOTE
        )
    table, split_count = _aggregate(scoped, keys, checked)
    if include_band:
        table = _ordered_dimension_bands(table, dimension, checked_bands)
    else:
        table = table.sort_values([dimension], kind="mergesort").reset_index(drop=True) if not table.empty else table
    table = _add_shares(table, keys, checked)
    unlabeled = work.loc[work[dimension].isna()]
    return _table_result(table, keys, note, work, split_count, unlabeled=unlabeled)


def _classified(frame: pd.DataFrame, bands: tuple[DiscountBand, ...]) -> pd.DataFrame:
    work = frame.copy()
    status: list[str] = []
    names: list[object] = []
    for value in work["discount"]:
        if value is None or pd.isna(value):
            status.append("missing")
            names.append(pd.NA)
            continue
        try:
            number = float(value)
        except (TypeError, ValueError):
            status.append("invalid")
            names.append(pd.NA)
            continue
        if not _is_accepted_discount(number):
            status.append("invalid")
            names.append(pd.NA)
            continue
        status.append("valid")
        names.append(discount_band_for(number, bands) or "Unbanded")
    work["_status"] = status
    work["_band"] = names
    work["discount_band"] = names
    return work


def _aggregate(
    lines: pd.DataFrame,
    keys: tuple[str, ...],
    population: pd.DataFrame,
) -> tuple[pd.DataFrame, int]:
    if lines.empty:
        return pd.DataFrame(columns=_measure_columns(keys, population)), 0
    grouped = lines.groupby(list(keys), dropna=False, sort=False)
    table = grouped.size().rename("line_count").to_frame()
    table["sales"] = grouped["sales"].sum(min_count=1)
    if "profit" in population.columns:
        table["profit"] = grouped["profit"].sum(min_count=1)
        table["profit_margin"] = grouped_profit_margin(lines, keys, table.index)
    if "quantity" in population.columns:
        table["quantity"] = grouped["quantity"].sum(min_count=1)
    if "discount" in lines.columns:
        accepted = lines.loc[_accepted_mask(lines["discount"])]
        if accepted.empty:
            table["average_discount"] = pd.NA
            table["median_discount"] = pd.NA
        else:
            accepted_values = accepted.groupby(list(keys), dropna=False, sort=False)["discount"]
            table["average_discount"] = accepted_values.mean().reindex(table.index)
            table["median_discount"] = accepted_values.median().reindex(table.index)
        discounted = lines.loc[_accepted_mask(lines["discount"]) & lines["discount"].gt(0)]
        if discounted.empty:
            table["discounted_line_count"] = 0
        else:
            counts = discounted.groupby(list(keys), dropna=False, sort=False).size()
            table["discounted_line_count"] = counts.reindex(table.index).fillna(0).astype(int)
        table["discounted_line_share"] = table["discounted_line_count"] / table["line_count"]
        if discounted.empty:
            table["discounted_sales"] = 0.0
        else:
            discounted_sales = discounted.groupby(list(keys), dropna=False, sort=False)["sales"].sum(min_count=1)
            table["discounted_sales"] = discounted_sales.reindex(table.index)
            observed = table["discounted_sales"].isna() & table["sales"].notna()
            table.loc[observed, "discounted_sales"] = 0.0
    table = table.reset_index()
    split_count = 0
    if "order_id" in population.columns:
        counts, split_count = _order_counts(lines, keys)
        table["order_count"] = [_count_for(row, keys, counts) for row in table.to_dict(orient="records")]
    return table, split_count


def _ordered_bands(table: pd.DataFrame, bands: tuple[DiscountBand, ...]) -> pd.DataFrame:
    if table.empty:
        return table
    order = {band.name: index for index, band in enumerate(bands)}
    order["Unbanded"] = len(order)
    table = table.copy()
    table["_order"] = table["discount_band"].map(lambda name: order.get(str(name), len(order)))
    return table.sort_values(["_order"], kind="mergesort").drop(columns=["_order"]).reset_index(drop=True)


def _ordered_dimension_bands(table: pd.DataFrame, dimension: str, bands: tuple[DiscountBand, ...]) -> pd.DataFrame:
    if table.empty:
        return table
    order = {band.name: index for index, band in enumerate(bands)}
    order["Unbanded"] = len(order)
    table = table.copy()
    table["_order"] = table["discount_band"].map(lambda name: order.get(str(name), len(order)))
    return (
        table.sort_values([dimension, "_order"], kind="mergesort").drop(columns=["_order"]).reset_index(drop=True)
    )


def _add_shares(table: pd.DataFrame, keys: tuple[str, ...], population: pd.DataFrame) -> pd.DataFrame:
    totals = summarise_lines(population)
    if table.empty:
        table = table.copy()
        table["sales_share"] = pd.Series(dtype="Float64")
        if "profit" in population.columns:
            table["profit_share"] = pd.Series(dtype="Float64")
        return table
    ordered = table.copy()
    ordered["sales_share"] = [_share(value, totals.sales_total) for value in ordered["sales"]]
    if "profit" in ordered.columns:
        ordered["profit_share"] = [profit_contribution_share(value, totals.profit_total) for value in ordered["profit"]]
    if "discounted_sales" in ordered.columns:
        ordered["discounted_sales_share"] = [_share(value, totals.sales_total) for value in ordered["discounted_sales"]]
    return ordered.loc[:, _display_columns(ordered, keys)].reset_index(drop=True)


def _table_result(
    table: pd.DataFrame,
    grouping: tuple[str, ...],
    note: str,
    classified: pd.DataFrame,
    split_count: int,
    unlabeled: pd.DataFrame,
) -> DiscountTable:
    missing = classified.loc[classified["_status"].eq("missing")]
    invalid = classified.loc[classified["_status"].eq("invalid")]
    notes = [note]
    if "profit" in classified.columns and (contribution_note := profit_contribution_note(summarise_lines(classified).profit_total)):
        notes.append(contribution_note)
    if len(missing):
        notes.append(f"{len(missing)} lines have no discount and were not treated as zero.")
    if len(invalid):
        notes.append(f"{len(invalid)} lines have a negative or non-finite discount and were not treated as zero.")
    if split_count == 1:
        notes.append("1 order has lines in more than one group and is not counted in a group's order total.")
    elif split_count > 1:
        notes.append(f"{split_count} orders have lines in more than one group and are not counted in a group's order total.")
    return DiscountTable(
        table=table,
        grouping=grouping,
        note=" ".join(notes),
        missing_line_count=len(missing),
        missing_sales=_observed_sum(missing, "sales"),
        invalid_line_count=len(invalid),
        invalid_sales=_observed_sum(invalid, "sales"),
        unlabeled_line_count=len(unlabeled),
        unlabeled_sales=_observed_sum(unlabeled, "sales"),
        split_order_count=split_count,
    )


def _order_counts(lines: pd.DataFrame, keys: tuple[str, ...]) -> tuple[dict[tuple[str | None, ...], int], int]:
    located = lines.loc[lines["order_id"].notna(), ["order_id", *keys]].copy()
    if located.empty:
        return {}, 0
    located["_signature"] = _signatures(located, keys)
    distinct = located.groupby("order_id", sort=False)["_signature"].nunique(dropna=False)
    split = int(distinct.gt(1).sum())
    stable_ids = distinct.loc[distinct.eq(1)].index
    stable = located.loc[located["order_id"].isin(stable_ids)]
    assigned = stable.groupby("order_id", sort=False)["_signature"].first()
    return assigned.value_counts().to_dict(), split


def _discounted_orders(frame: pd.DataFrame, discounted: pd.Series) -> int | None:
    if "order_id" not in frame.columns:
        return None
    orders = frame.loc[discounted & frame["order_id"].notna(), "order_id"]
    return int(orders.nunique(dropna=True))


def _validate_bands(bands: tuple[DiscountBand, ...]) -> tuple[DiscountBand, ...]:
    if not isinstance(bands, tuple) or not bands:
        raise AnalyticsDataError("Discount bands must contain at least one interval.", code="invalid_input")
    names = [band.name for band in bands]
    if any(not isinstance(name, str) or not name.strip() for name in names) or len(set(names)) != len(names):
        raise AnalyticsDataError("Discount band names must be unique and non-blank.", code="invalid_input")
    open_bands = 0
    for band in bands:
        try:
            lower = float(band.lower)
            upper = None if band.upper is None else float(band.upper)
        except (TypeError, ValueError) as exc:
            raise AnalyticsDataError("Discount band boundaries must be numeric.", code="invalid_input") from exc
        if not math.isfinite(lower) or lower < 0 or (upper is not None and (not math.isfinite(upper) or upper < 0)):
            raise AnalyticsDataError(
                "Discount band boundaries must be finite and at least 0.",
                code="invalid_input",
            )
        if upper is None:
            open_bands += 1
        elif upper < lower:
            raise AnalyticsDataError(
                f"Discount band {band.name} has an upper bound below its lower bound.",
                code="invalid_input",
            )
    if open_bands > 1:
        raise AnalyticsDataError("Only one discount band may have no upper bound.", code="invalid_input")
    if _bands_overlap(bands):
        raise AnalyticsDataError("Discount bands overlap. Each value must belong to one band.", code="invalid_input")
    return bands


def _bands_overlap(bands: tuple[DiscountBand, ...]) -> bool:
    for index, first in enumerate(bands):
        for second in bands[index + 1 :]:
            if _intervals_overlap(first, second):
                return True
    return False


def _intervals_overlap(first: DiscountBand, second: DiscountBand) -> bool:
    probe = [float(first.lower), float(second.lower)]
    if first.upper is not None:
        probe.append(float(first.upper))
    if second.upper is not None:
        probe.append(float(second.upper))
    for value in probe:
        if _contains(first, value) and _contains(second, value):
            return True
        nudged = value + 1e-9
        if _contains(first, nudged) and _contains(second, nudged):
            return True
    return False


def _contains(band: DiscountBand, number: float) -> bool:
    if band.upper is not None and band.lower == band.upper:
        return number == band.lower
    if band.upper is None:
        return number > band.lower
    return band.lower < number <= band.upper


def _is_accepted_discount(number: float) -> bool:
    return math.isfinite(number) and number >= 0


def _accepted_mask(values: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(values, errors="coerce")
    return numeric.notna() & numeric.map(lambda value: _is_accepted_discount(float(value)))


def _valid_discounts(values: pd.Series) -> pd.Series:
    return _accepted_mask(values)


def _band_note(bands: tuple[DiscountBand, ...]) -> str:
    rendered = ", ".join(_band_label(band) for band in bands)
    return (
        "Accepted discounts are finite and at least 0. Values are not rescaled. Rates above 100% match no default band. "
        f"Bands: {rendered}."
    )


def _band_label(band: DiscountBand) -> str:
    if band.upper is not None and band.lower == band.upper:
        return f"{band.name} (exactly {band.lower:g})"
    if band.upper is None:
        return f"{band.name} (greater than {band.lower:g})"
    return f"{band.name} (greater than {band.lower:g} and at most {band.upper:g})"


def _measure_columns(keys: tuple[str, ...], population: pd.DataFrame) -> list[str]:
    columns = [*keys, "sales"]
    if "profit" in population.columns:
        columns.extend(["profit", "profit_margin"])
    if "quantity" in population.columns:
        columns.append("quantity")
    columns.extend(
        [
            "line_count",
            "average_discount",
            "median_discount",
            "discounted_line_count",
            "discounted_line_share",
            "discounted_sales",
        ]
    )
    if "order_id" in population.columns:
        columns.append("order_count")
    return columns


def _display_columns(table: pd.DataFrame, keys: tuple[str, ...]) -> list[str]:
    preferred = [
        *keys,
        "sales",
        "profit",
        "profit_margin",
        "quantity",
        "line_count",
        "order_count",
        "average_discount",
        "median_discount",
        "discounted_line_count",
        "discounted_line_share",
        "discounted_sales",
        "sales_share",
        "profit_share",
        "discounted_sales_share",
    ]
    return [name for name in preferred if name in table.columns]


def _signatures(frame: pd.DataFrame, keys: tuple[str, ...]) -> pd.Series:
    tokens = [frame[key].map(_token) for key in keys]
    return pd.Series(list(zip(*tokens, strict=True)), index=frame.index)


def _count_for(row: dict[str, object], keys: tuple[str, ...], counts: dict[tuple[str | None, ...], int]) -> int:
    signature = tuple(_token(row[key]) for key in keys)
    return int(counts.get(signature, 0))


def _token(value: object) -> str | None:
    if value is None or pd.isna(value):
        return None
    if isinstance(value, float):
        return repr(value)
    return str(value)


def _require_profit(frame: pd.DataFrame) -> pd.DataFrame:
    checked = _require_discount(frame)
    if "profit" not in checked.columns:
        raise AnalyticsDataError(
            "Discount profitability needs a profit column. Profit was not calculated from other fields.",
            code="missing_field",
        )
    return checked


def _require_discount(frame: pd.DataFrame) -> pd.DataFrame:
    checked = validate_analytics_frame(frame)
    if "discount" not in checked.columns or "sales" not in checked.columns:
        raise AnalyticsDataError("Discount analytics needs discount and sales.", code="missing_field")
    return checked


def _share(value: object, total: float | None) -> object:
    if value is None or pd.isna(value) or total is None or total == 0:
        return pd.NA
    return float(value) / float(total)


def _average(values: pd.Series) -> float | None:
    if values.empty or not values.notna().any():
        return None
    return float(values.mean())


def _median(values: pd.Series) -> float | None:
    if values.empty or not values.notna().any():
        return None
    return float(values.median())


def _consistent_name(values: pd.Series) -> object:
    names = values.dropna().astype("string").drop_duplicates()
    if len(names) == 1:
        return names.iloc[0]
    return pd.NA


def _names_conflict(values: pd.Series) -> bool:
    return int(values.dropna().astype("string").nunique()) > 1


def _observed_sum(frame: pd.DataFrame, column: str) -> float | None:
    if frame.empty or column not in frame.columns or not frame[column].notna().any():
        return None
    return float(frame[column].sum(min_count=1))
