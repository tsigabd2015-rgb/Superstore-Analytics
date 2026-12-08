"""Product analytics for any canonical order-line table.

One row is one order line. Category and subcategory rows keep lines that have
no label, and those rows are marked unlabeled. Product rows are different:
lines with no product id, or no product name when that is the grouping key,
stay out of the product list and are not treated as one product.

A product id is the grouping key when it is present. The product name is
shown only when every recorded name for that id is the same. Conflicting
names are listed and left unresolved. When no product id exists, products are
grouped by product name.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from src.analytics.aggregates import profit_margin, summarise_lines
from src.analytics.input import AnalyticsDataError, validate_analytics_frame

_PRODUCT_KEYS = ("product_id", "product_name")


@dataclass(frozen=True)
class ProductGrouping:
    """A product aggregation and the rule used to build it."""

    table: pd.DataFrame
    grouping: tuple[str, ...]
    note: str | None
    unidentified_line_count: int
    unidentified_sales: float | None
    unidentified_profit: float | None


def category_performance(frame: pd.DataFrame) -> ProductGrouping:
    """Return sales and optional profit, quantity, and product counts by category.

    Args:
        frame: Canonical order lines. The object is not modified.

    Returns:
        One row per category, including an unlabeled row when category is missing.

    Raises:
        AnalyticsDataError: ``category`` or ``sales`` is missing, or a present
            canonical column has the wrong type.
    """
    checked = _require(frame, ("category", "sales"), "Category analysis needs category and sales.")
    return _group_performance(
        checked,
        ("category",),
        unlabeled="keep",
        base_note="Categories are grouped by category.",
    )


def subcategory_performance(frame: pd.DataFrame) -> ProductGrouping:
    """Return the category metrics by subcategory.

    The grouping includes ``category`` when that column exists. Otherwise the
    rows are grouped by ``sub_category`` alone.

    Args:
        frame: Canonical order lines. The object is not modified.

    Returns:
        One row per subcategory grouping, including an unlabeled row when the
        grouping value is missing.

    Raises:
        AnalyticsDataError: ``sub_category`` or ``sales`` is missing, or a
            present canonical column has the wrong type.
    """
    checked = _require(frame, ("sub_category", "sales"), "Subcategory analysis needs sub_category and sales.")
    if "category" in checked.columns:
        keys = ("category", "sub_category")
        note = "Subcategories are grouped by category and sub_category."
    else:
        keys = ("sub_category",)
        note = "Category is unavailable. Subcategories are grouped by sub_category alone."
    return _group_performance(checked, keys, unlabeled="keep", base_note=note)


def product_performance(frame: pd.DataFrame) -> ProductGrouping:
    """Return one row per product, with contribution and Pareto columns.

    Products are grouped by ``product_id`` when that column exists, and by
    ``product_name`` otherwise. Sales share uses the dataset's total sales.
    Cumulative sales contribution follows the sales ranking. Cumulative profit
    contribution follows the profit ranking.

    Args:
        frame: Canonical order lines. The object is not modified.

    Returns:
        Product totals, shares, ranks, and cumulative contribution.

    Raises:
        AnalyticsDataError: ``sales`` is missing, both product fields are
            missing, or a present canonical column has the wrong type.
    """
    checked = _require_product(frame)
    return _product_table(checked)


def product_pareto(frame: pd.DataFrame) -> ProductGrouping:
    """Return products ranked by sales with cumulative contribution.

    Args:
        frame: Canonical order lines. The object is not modified.

    Returns:
        The product table sorted by sales rank. Profit rank and cumulative
        profit contribution are included when profit is present.
    """
    return product_performance(frame)


def top_products(frame: pd.DataFrame, *, limit: int = 10) -> pd.DataFrame:
    """Return the highest-sales products.

    Args:
        frame: Canonical order lines. The object is not modified.
        limit: Maximum number of products. Ties are broken by the product key.

    Returns:
        Up to ``limit`` product rows in sales-rank order.
    """
    count = _positive_limit(limit)
    return product_performance(frame).table.head(count).reset_index(drop=True)


def top_products_by_profit(frame: pd.DataFrame, *, limit: int = 10) -> pd.DataFrame:
    """Return the highest-profit products.

    Args:
        frame: Canonical order lines. The object is not modified.
        limit: Maximum number of products.

    Returns:
        Up to ``limit`` products with recorded profit, highest profit first.

    Raises:
        AnalyticsDataError: The profit column is absent.
    """
    return _profit_extreme(frame, limit=limit, highest=True)


def bottom_products_by_profit(frame: pd.DataFrame, *, limit: int = 10) -> pd.DataFrame:
    """Return the lowest-profit products.

    Args:
        frame: Canonical order lines. The object is not modified.
        limit: Maximum number of products.

    Returns:
        Up to ``limit`` products with recorded profit, lowest profit first.

    Raises:
        AnalyticsDataError: The profit column is absent.
    """
    return _profit_extreme(frame, limit=limit, highest=False)


def loss_making_products(frame: pd.DataFrame) -> pd.DataFrame:
    """Return products whose total profit is below zero.

    Args:
        frame: Canonical order lines. The object is not modified.

    Returns:
        Every product with a negative profit total, lowest profit first.

    Raises:
        AnalyticsDataError: The profit column is absent.
    """
    checked = _require_recorded_profit(frame)
    table = _product_table(checked).table
    losses = table.loc[table["profit"].notna() & table["profit"].lt(0)].sort_values(
        ["profit", *_sort_keys(table)],
        ascending=[True, *_ascending_keys(table)],
        na_position="last",
        kind="mergesort",
    )
    return losses.reset_index(drop=True)


def product_identity_conflicts(frame: pd.DataFrame) -> pd.DataFrame:
    """Return product ids that have more than one recorded product name.

    The names are listed separately. They are not merged into one label, and
    the lines are not removed.

    Args:
        frame: Canonical order lines. The object is not modified.

    Returns:
        One row per conflicting id and name, with the line count of that pair.
        The result is empty when either column is absent or no id conflicts.
    """
    checked = validate_analytics_frame(frame)
    columns = ["product_id", "product_name", "line_count"]
    if "product_id" not in checked.columns or "product_name" not in checked.columns:
        return pd.DataFrame(columns=columns)
    named = checked.loc[checked["product_id"].notna() & checked["product_name"].notna()]
    if named.empty:
        return pd.DataFrame(columns=columns)
    counts = (
        named.groupby(["product_id", "product_name"], dropna=False, sort=False)
        .size()
        .rename("line_count")
        .reset_index()
    )
    repeated = counts.groupby("product_id", sort=False)["product_name"].nunique()
    conflict_ids = repeated.loc[repeated.gt(1)].index
    conflicts = counts.loc[counts["product_id"].isin(conflict_ids)].sort_values(
        ["product_id", "product_name"],
        kind="mergesort",
    )
    return conflicts.loc[:, columns].reset_index(drop=True)


def _group_performance(
    frame: pd.DataFrame,
    keys: tuple[str, ...],
    *,
    unlabeled: str,
    base_note: str,
) -> ProductGrouping:
    if unlabeled == "exclude":
        identified = frame.loc[frame[keys[0]].notna()].copy()
        missing = frame.loc[frame[keys[0]].isna()].copy()
    else:
        identified = frame
        missing = frame.loc[frame[list(keys)].isna().any(axis=1)].copy()
    table = _aggregate(identified, keys, frame)
    table = _add_common_measures(table, frame, keys)
    notes = [base_note]
    if unlabeled == "keep" and not missing.empty:
        notes.append("Lines with a missing grouping value stay on an unlabeled row and are not given a name.")
    if unlabeled == "exclude" and not missing.empty:
        notes.append(_excluded_lines_note(len(missing), keys[0]))
    _append_total_notes(notes, frame)
    return ProductGrouping(
        table=table,
        grouping=keys,
        note=" ".join(notes),
        unidentified_line_count=0 if unlabeled == "keep" else len(missing),
        unidentified_sales=None if unlabeled == "keep" else _observed_sum(missing, "sales"),
        unidentified_profit=None if unlabeled == "keep" or "profit" not in frame.columns else _observed_sum(missing, "profit"),
    )


def _product_table(frame: pd.DataFrame) -> ProductGrouping:
    if "product_id" in frame.columns:
        key = "product_id"
        notes = [
            "Products are grouped by product_id.",
            "A product name is shown only when every recorded name for that id is the same.",
            "Conflicting names are left unresolved.",
        ]
    else:
        key = "product_name"
        notes = [
            "product_id is unavailable. Products are grouped by product_name.",
        ]
    grouped = _group_performance(frame, (key,), unlabeled="exclude", base_note=" ".join(notes))
    table = grouped.table
    if key == "product_id" and "product_name" in frame.columns:
        if table.empty:
            table["product_name"] = pd.Series(dtype="string")
            table["name_conflict"] = pd.Series(dtype=bool)
        else:
            identified = frame.loc[frame["product_id"].notna()]
            names = identified.groupby("product_id", dropna=False, sort=False)["product_name"].agg(_consistent_name)
            conflicts = identified.groupby("product_id", dropna=False, sort=False)["product_name"].agg(_names_conflict)
            table = table.merge(names.rename("product_name"), left_on="product_id", right_index=True, how="left")
            table = table.merge(conflicts.rename("name_conflict"), left_on="product_id", right_index=True, how="left")
            table["name_conflict"] = table["name_conflict"].fillna(False).astype(bool)
            conflict_count = int(table["name_conflict"].sum())
            if conflict_count == 1:
                notes.append("1 product id has more than one product name.")
            elif conflict_count > 1:
                notes.append(f"{conflict_count} product ids have more than one product name.")
    table = _add_pareto(table, frame, (key,))
    if grouped.unidentified_line_count:
        notes.append(_excluded_lines_note(grouped.unidentified_line_count, key))
    _append_total_notes(notes, frame)
    return ProductGrouping(
        table=table,
        grouping=(key,),
        note=" ".join(notes),
        unidentified_line_count=grouped.unidentified_line_count,
        unidentified_sales=grouped.unidentified_sales,
        unidentified_profit=grouped.unidentified_profit,
    )


def _aggregate(frame: pd.DataFrame, keys: tuple[str, ...], available: pd.DataFrame) -> pd.DataFrame:
    columns = _aggregate_columns(keys, available)
    if frame.empty:
        return pd.DataFrame(columns=columns)
    grouped = frame.groupby(list(keys), dropna=False, sort=False)
    table = grouped.size().rename("line_count").to_frame()
    table["sales"] = grouped["sales"].sum(min_count=1)
    if "profit" in available.columns:
        table["profit"] = grouped["profit"].sum(min_count=1)
        table["profit_margin"] = _margins(table["sales"], table["profit"])
    if "quantity" in available.columns:
        table["quantity"] = grouped["quantity"].sum(min_count=1)
    if "product_count" in columns:
        identity = "product_id" if "product_id" in available.columns else "product_name"
        table["product_count"] = grouped[identity].nunique(dropna=True)
    if "order_count" in columns:
        table["order_count"] = grouped["order_id"].nunique(dropna=True)
    return table.reset_index().loc[:, columns]


def _aggregate_columns(keys: tuple[str, ...], available: pd.DataFrame) -> list[str]:
    columns = [*keys, "line_count", "sales"]
    if "profit" in available.columns:
        columns.extend(["profit", "profit_margin"])
    if "quantity" in available.columns:
        columns.append("quantity")
    if ("product_id" in available.columns and "product_id" not in keys) or (
        "product_name" in available.columns and "product_name" not in keys and "product_id" not in available.columns
    ):
        columns.append("product_count")
    if "order_id" in available.columns:
        columns.append("order_count")
    return columns


def _add_common_measures(table: pd.DataFrame, population: pd.DataFrame, keys: tuple[str, ...]) -> pd.DataFrame:
    totals = summarise_lines(population)
    ordered = table.sort_values(
        ["sales", *keys],
        ascending=[False, *_ascending_keys_for(keys)],
        na_position="last",
        kind="mergesort",
    ).reset_index(drop=True)
    ordered["sales_share"] = [_share(value, totals.sales_total) for value in ordered["sales"]]
    ordered["labeled"] = ordered.loc[:, list(keys)].notna().all(axis=1)
    return _select_columns(ordered, keys, include_pareto=False)


def _add_pareto(table: pd.DataFrame, population: pd.DataFrame, keys: tuple[str, ...]) -> pd.DataFrame:
    totals = summarise_lines(population)
    ordered = table.sort_values(
        ["sales", *keys],
        ascending=[False, *_ascending_keys_for(keys)],
        na_position="last",
        kind="mergesort",
    ).reset_index(drop=True)
    ordered["sales_share"] = [_share(value, totals.sales_total) for value in ordered["sales"]]
    ordered["sales_rank"] = ordered["sales"].rank(method="min", ascending=False)
    ordered["cumulative_sales_share"] = pd.Series(ordered["sales_share"], dtype="Float64").cumsum()
    if "profit" in ordered.columns:
        ordered["profit_share"] = [_share(value, totals.profit_total) for value in ordered["profit"]]
        ordered["profit_rank"] = ordered["profit"].rank(method="min", ascending=False)
        profit_order = ordered.sort_values(
            ["profit", *keys],
            ascending=[False, *_ascending_keys_for(keys)],
            na_position="last",
            kind="mergesort",
        )
        cumulative = pd.Series(profit_order["profit_share"], dtype="Float64").cumsum()
        cumulative.index = profit_order.index
        ordered["cumulative_profit_share"] = cumulative.sort_index()
    return _select_columns(ordered, keys, include_pareto=True)


def _select_columns(table: pd.DataFrame, keys: tuple[str, ...], *, include_pareto: bool) -> pd.DataFrame:
    columns = list(keys)
    if "product_name" in table.columns and "product_name" not in columns:
        columns.append("product_name")
    if "name_conflict" in table.columns:
        columns.append("name_conflict")
    columns.append("sales")
    for name in ("profit", "profit_margin", "quantity", "line_count", "product_count", "order_count"):
        if name in table.columns or name == "line_count":
            if name in table.columns:
                columns.append(name)
    columns.append("sales_share")
    if include_pareto:
        columns.extend(["sales_rank", "cumulative_sales_share"])
        for name in ("profit_share", "profit_rank", "cumulative_profit_share"):
            if name in table.columns:
                columns.append(name)
    else:
        columns.append("labeled")
    return table.loc[:, columns].reset_index(drop=True)


def _profit_extreme(frame: pd.DataFrame, *, limit: int, highest: bool) -> pd.DataFrame:
    count = _positive_limit(limit)
    checked = _require_recorded_profit(frame)
    table = _product_table(checked).table
    ranked = table.loc[table["profit"].notna()].sort_values(
        ["profit", *_sort_keys(table)],
        ascending=[not highest, *_ascending_keys(table)],
        na_position="last",
        kind="mergesort",
    )
    return ranked.head(count).reset_index(drop=True)


def _require_recorded_profit(frame: pd.DataFrame) -> pd.DataFrame:
    checked = _require_product(frame)
    if "profit" not in checked.columns:
        raise AnalyticsDataError(
            "Profit rankings need a profit column. Profit was not calculated from other fields.",
            code="missing_field",
        )
    return checked


def _require_product(frame: pd.DataFrame) -> pd.DataFrame:
    checked = _require(frame, ("sales",), "Product analysis needs sales.")
    if not any(name in checked.columns for name in _PRODUCT_KEYS):
        raise AnalyticsDataError(
            "Product analysis needs product_id or product_name.",
            code="missing_field",
        )
    return checked


def _require(frame: pd.DataFrame, columns: tuple[str, ...], message: str) -> pd.DataFrame:
    checked = validate_analytics_frame(frame)
    if any(name not in checked.columns for name in columns):
        raise AnalyticsDataError(message, code="missing_field")
    return checked


def _positive_limit(limit: int) -> int:
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise AnalyticsDataError("The product limit must be a positive integer.", code="invalid_input")
    return limit


def _margins(sales: pd.Series, profit: pd.Series) -> pd.Series:
    values: list[object] = []
    for sale, gain in zip(sales, profit, strict=True):
        sale_value = None if pd.isna(sale) else float(sale)
        gain_value = None if pd.isna(gain) else float(gain)
        margin, _note = profit_margin(gain_value, sale_value)
        values.append(pd.NA if margin is None else margin)
    return pd.Series(values, index=sales.index, dtype="Float64")


def _share(value: object, total: float | None) -> object:
    if value is None or pd.isna(value) or total is None or total == 0:
        return pd.NA
    return float(value) / float(total)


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


def _excluded_lines_note(count: int, key: str) -> str:
    if count == 1:
        return (
            f"1 line has no {key} and is excluded from the product list. "
            "It is not treated as a product."
        )
    return (
        f"{count} lines have no {key} and are excluded from the product list. "
        "They are not treated as one product."
    )


def _append_total_notes(notes: list[str], frame: pd.DataFrame) -> None:
    totals = summarise_lines(frame)
    if totals.sales_total == 0:
        notes.append("Sales contribution is undefined because total sales are zero.")
    if "profit" in frame.columns and totals.profit_total == 0:
        notes.append("Profit contribution is undefined because total profit is zero.")


def _sort_keys(table: pd.DataFrame) -> list[str]:
    return [name for name in ("product_id", "product_name", "category", "sub_category") if name in table.columns]


def _ascending_keys(table: pd.DataFrame) -> list[bool]:
    return [True for _name in _sort_keys(table)]


def _ascending_keys_for(keys: tuple[str, ...]) -> list[bool]:
    return [True for _name in keys]
