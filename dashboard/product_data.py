"""Product analytics figures for one canonical order-line table.

The calculations come from the product analytics engine. This module chooses
which of those results to show and does not replace their totals. It does not
import Streamlit or Plotly.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date

import pandas as pd

from dashboard.components.empty_selection import note_for_empty_selection
from dashboard.overview_data import ChartSeries, KpiValue, slice_by_order_date
from src.analytics.aggregates import (
    PROFIT_MARGIN_DEFINITION,
    LineTotals,
    format_currency,
    missing_profit_notice,
    summarise_lines,
)
from src.analytics.explanations import (
    DEFAULT_THRESHOLDS,
    EMPTY_EXPLANATION,
    Explanation,
    explain_products,
)
from src.analytics.products import (
    bottom_products_by_profit,
    category_performance,
    loss_making_products,
    product_identity_conflicts,
    product_pareto,
    product_performance,
    subcategory_performance,
    top_products,
    top_products_by_profit,
)

DEFAULT_LIMIT = 10
DEFAULT_THRESHOLD = 0.8
_PROFIT_ABSENT = "Profit was not recorded. It is not calculated from cost."
_PRODUCT_ABSENT = "This measure needs product_id or product_name. Category alone does not identify a product."


@dataclass(frozen=True)
class ProductModel:
    """KPIs, charts, tables, and CSV text for one filtered product view."""

    kpis: tuple[KpiValue, ...]
    notes: tuple[str, ...]
    sales_by_category: ChartSeries | None
    profit_by_category: ChartSeries | None
    margin_by_category: ChartSeries | None
    contribution_by_category: ChartSeries | None
    category_table: pd.DataFrame
    category_note: str | None
    sales_by_subcategory: ChartSeries | None
    profit_by_subcategory: ChartSeries | None
    margin_by_subcategory: ChartSeries | None
    top_subcategories: ChartSeries | None
    bottom_subcategories: ChartSeries | None
    subcategory_table: pd.DataFrame
    subcategory_note: str | None
    top_by_sales: ChartSeries | None
    top_by_profit: ChartSeries | None
    bottom_by_profit: ChartSeries | None
    loss_chart: ChartSeries | None
    product_table: pd.DataFrame
    product_note: str | None
    loss_table: pd.DataFrame
    pareto: ChartSeries | None
    pareto_table: pd.DataFrame
    pareto_note: str | None
    products_to_threshold: int | None
    conflicts: pd.DataFrame
    conflict_note: str | None
    category_csv: str | None
    product_csv: str | None
    loss_csv: str | None
    pareto_csv: str | None
    conflict_csv: str | None
    insight: str | None = None
    explanation: Explanation = EMPTY_EXPLANATION


def product_cache_key(
    dataset_id: str,
    start: date | None,
    end: date | None,
    category: str | None,
    subcategory: str | None,
    limit: int,
    threshold: float,
) -> str:
    """Return the cache key for one dataset, filter, limit, and threshold."""
    start_text = "all" if start is None else start.isoformat()
    end_text = "all" if end is None else end.isoformat()
    return (
        f"products|{dataset_id}|{start_text}|{end_text}|{category or ''}|{subcategory or ''}|"
        f"{limit}|{threshold:.2f}"
    )


def load_products(
    cache: dict[str, object],
    dataset_id: str,
    frame: pd.DataFrame,
    start: date | None,
    end: date | None,
    category: str | None,
    subcategory: str | None,
    limit: int,
    threshold: float,
) -> ProductModel:
    """Return a cached product view, building it when the key is new."""
    key = product_cache_key(dataset_id, start, end, category, subcategory, limit, threshold)
    found = cache.get(key)
    if isinstance(found, ProductModel):
        return found
    model = build_products(frame, start, end, category, subcategory, limit, threshold)
    cache[key] = model
    return model


def build_products(
    frame: pd.DataFrame,
    start: date | None,
    end: date | None,
    category: str | None = None,
    subcategory: str | None = None,
    limit: int = DEFAULT_LIMIT,
    threshold: float = DEFAULT_THRESHOLD,
) -> ProductModel:
    """Build the product page for the selected filters.

    Args:
        frame: Canonical order lines. The object is not modified.
        start: First order date to include, or ``None`` when dates are not filtered.
        end: Last order date to include.
        category: One category, or ``None`` for every category.
        subcategory: One subcategory, or ``None`` for every subcategory.
        limit: Maximum products or subcategories in the ranking charts.
        threshold: Cumulative sales share used for the concentration count.

    Returns:
        KPI cards, charts, tables, and CSV text.
    """
    scoped = _apply_filters(frame, start, end, category, subcategory)
    columns = set(scoped.columns)
    has_profit = "profit" in columns
    has_category = "category" in columns
    has_subcategory = "sub_category" in columns
    has_product = "product_id" in columns or "product_name" in columns
    has_identity = "product_id" in columns and "product_name" in columns
    count = limit if isinstance(limit, int) and limit >= 1 else DEFAULT_LIMIT
    share_threshold = threshold if 0 < threshold <= 1 else DEFAULT_THRESHOLD

    totals = summarise_lines(scoped)
    categories = category_performance(scoped) if has_category else None
    subcategories = subcategory_performance(scoped) if has_subcategory else None
    performance = product_performance(scoped) if has_product else None
    pareto_result = product_pareto(scoped) if has_product else None
    ranked_sales = top_products(scoped, limit=count) if has_product else None
    ranked_profit = top_products_by_profit(scoped, limit=count) if has_product and has_profit else None
    ranked_bottom = bottom_products_by_profit(scoped, limit=count) if has_product and has_profit else None
    losses = loss_making_products(scoped) if has_product and has_profit else None
    conflicts = product_identity_conflicts(scoped) if has_identity else None

    category_table = categories.table if categories is not None else _empty()
    subcategory_table = subcategories.table if subcategories is not None else _empty()
    pareto_table = pareto_result.table if pareto_result is not None else _empty()
    product_table = performance.table if performance is not None else _empty()
    loss_table = losses if losses is not None else _empty()
    conflict_table = conflicts if conflicts is not None else _empty()
    labeled_categories = _labeled(category_table)
    labeled_subcategories = _labeled(subcategory_table)

    return ProductModel(
        kpis=_kpis(
            totals,
            category_count=None if categories is None else int(labeled_categories.shape[0]),
            product_count=None if performance is None else int(product_table.shape[0]),
            loss_count=None if losses is None else int(loss_table.shape[0]),
            has_profit=has_profit,
            has_category=has_category,
            has_product=has_product,
        ),
        notes=tuple(_notes(frame, scoped, start, end, category, subcategory, performance)),
        sales_by_category=_measure_chart(labeled_categories, "category", "sales", "Sales by category", "Sales", "#1F6FEB"),
        profit_by_category=_measure_chart(labeled_categories, "category", "profit", "Profit by category", "Profit", "#16345C"),
        margin_by_category=_share_chart(labeled_categories, "category", "profit_margin", "Profit margin by category", "Profit margin"),
        contribution_by_category=_share_chart(labeled_categories, "category", "sales_share", "Sales contribution by category", "Sales contribution"),
        category_table=category_table,
        category_note=None if categories is None else categories.note,
        sales_by_subcategory=_measure_chart(labeled_subcategories, _subcategory_label, "sales", "Sales by subcategory", "Sales", "#1F6FEB"),
        profit_by_subcategory=_measure_chart(labeled_subcategories, _subcategory_label, "profit", "Profit by subcategory", "Profit", "#16345C"),
        margin_by_subcategory=_share_chart(labeled_subcategories, _subcategory_label, "profit_margin", "Profit margin by subcategory", "Profit margin"),
        top_subcategories=_ranked_subcategories(labeled_subcategories, count, bottom=False),
        bottom_subcategories=_ranked_subcategories(labeled_subcategories, count, bottom=True),
        subcategory_table=subcategory_table,
        subcategory_note=None if subcategories is None else subcategories.note,
        top_by_sales=None if ranked_sales is None else _product_chart(ranked_sales, "sales", "Top products by sales", "Sales"),
        top_by_profit=None if ranked_profit is None else _product_chart(ranked_profit, "profit", "Top products by profit", "Profit"),
        bottom_by_profit=None if ranked_bottom is None else _product_chart(ranked_bottom, "profit", "Bottom products by profit", "Profit"),
        loss_chart=None if losses is None else _product_chart(loss_table.head(count), "profit", "Loss-making products", "Profit"),
        product_table=product_table,
        product_note=None if performance is None else performance.note,
        loss_table=loss_table,
        pareto=_pareto_chart(pareto_table),
        pareto_table=pareto_table,
        pareto_note=_pareto_note(pareto_table, share_threshold),
        products_to_threshold=_products_to_threshold(pareto_table, share_threshold),
        conflicts=conflict_table,
        conflict_note=_conflict_note(conflict_table, has_identity),
        category_csv=None if categories is None else category_table.to_csv(index=False),
        product_csv=None if performance is None else product_table.to_csv(index=False),
        loss_csv=None if losses is None else loss_table.to_csv(index=False),
        pareto_csv=None if pareto_result is None else pareto_table.to_csv(index=False),
        conflict_csv=None if conflicts is None else conflict_table.to_csv(index=False),
        insight=_insight(labeled_categories, labeled_subcategories),
        explanation=explain_products(
            scoped,
            thresholds=replace(DEFAULT_THRESHOLDS, concentration_share=share_threshold),
        ),
    )


def _apply_filters(
    frame: pd.DataFrame,
    start: date | None,
    end: date | None,
    category: str | None,
    subcategory: str | None,
) -> pd.DataFrame:
    scoped = slice_by_order_date(frame, start, end) if start is not None and end is not None else frame.copy()
    if category and "category" in scoped.columns:
        scoped = scoped.loc[scoped["category"].eq(category)].copy()
    if subcategory and "sub_category" in scoped.columns:
        scoped = scoped.loc[scoped["sub_category"].eq(subcategory)].copy()
    return scoped


def _kpis(
    totals: LineTotals,
    *,
    category_count: int | None,
    product_count: int | None,
    loss_count: int | None,
    has_profit: bool,
    has_category: bool,
    has_product: bool,
) -> tuple[KpiValue, ...]:
    sales_total = totals.sales_total
    profit_total = totals.profit_total
    sales = _money_kpi("Total Sales", sales_total, absent_note="No order lines match the selected filters.")
    if not has_profit:
        profit = KpiValue("Total Profit", "Unavailable", False, _PROFIT_ABSENT)
        margin = KpiValue("Profit Margin", "Unavailable", False, _PROFIT_ABSENT)
    else:
        profit = _money_kpi("Total Profit", profit_total, absent_note="No recorded profit matches the selected filters.")
        margin_value, margin_note = totals.profit_margin, totals.margin_note
        margin = (
            KpiValue("Profit Margin", "Unavailable", False, margin_note)
            if margin_value is None
            else KpiValue("Profit Margin", f"{margin_value:.1%}", True, PROFIT_MARGIN_DEFINITION)
        )
    products = (
        KpiValue("Distinct Products", "Unavailable", False, _PRODUCT_ABSENT)
        if product_count is None
        else KpiValue("Distinct Products", f"{product_count:,}", True, None)
    )
    categories = (
        KpiValue("Number of Categories", "Unavailable", False, "Category is not in this dataset.")
        if not has_category or category_count is None
        else KpiValue("Number of Categories", f"{category_count:,}", True, None)
    )
    if loss_count is None:
        losses = KpiValue(
            "Loss-Making Products",
            "Unavailable",
            False,
            _PROFIT_ABSENT if not has_profit else _PRODUCT_ABSENT,
        )
    else:
        losses = KpiValue("Loss-Making Products", f"{loss_count:,}", True, None)
    return (sales, profit, margin, products, categories, losses)


def _insight(categories: pd.DataFrame, subcategories: pd.DataFrame) -> str | None:
    sentences: list[str] = []
    if not categories.empty and {"category", "sales"} <= set(categories.columns):
        named = categories.loc[categories["category"].notna() & categories["sales"].notna()]
        if not named.empty:
            lead = named.sort_values(["sales", "category"], ascending=[False, True], kind="mergesort").iloc[0]
            sentences.append(
                f"{lead['category']} has the highest category sales at {format_currency(float(lead['sales']))}."
            )
    if not subcategories.empty and "profit" in subcategories.columns and "sub_category" in subcategories.columns:
        losses = subcategories.loc[
            subcategories["sub_category"].notna() & subcategories["profit"].notna() & subcategories["profit"].lt(0)
        ]
        if not losses.empty:
            names = ", ".join(str(value) for value in losses.sort_values("sub_category")["sub_category"])
            sentences.append(f"{names} have negative total profit in this selection.")
    if "product_id" in set(categories.columns) | set(subcategories.columns):
        sentences.append("Product rankings use product id when a product name is missing or conflicts.")
    if not sentences:
        return None
    return " ".join(sentences)


def _money_kpi(label: str, value: float | None, *, absent_note: str) -> KpiValue:
    if value is None:
        return KpiValue(label, "Unavailable", False, absent_note)
    return KpiValue(label, format_currency(value), True, None)


def _notes(
    frame: pd.DataFrame,
    scoped: pd.DataFrame,
    start: date | None,
    end: date | None,
    category: str | None,
    subcategory: str | None,
    pareto: object,
) -> list[str]:
    notes: list[str] = []
    if start is not None and end is not None:
        notes.append(f"Selected order dates: {start:%d %b %Y} to {end:%d %b %Y}.")
        if "order_date" in frame.columns:
            missing = int(frame["order_date"].isna().sum())
            if missing == 1:
                notes.append("1 line has no order date and is outside this range.")
            elif missing:
                notes.append(f"{missing:,} lines have no order date and are outside this range.")
    else:
        notes.append("Order date is not used for this view.")
    if category:
        notes.append(f"Category: {category}.")
    if subcategory:
        notes.append(f"Subcategory: {subcategory}.")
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
    if pareto is not None and getattr(pareto, "note", None):
        notes.append(str(pareto.note))
    return notes


def _labeled(table: pd.DataFrame) -> pd.DataFrame:
    if table.empty or "labeled" not in table.columns:
        return table.iloc[0:0].copy()
    return table.loc[table["labeled"].fillna(False)].copy()


def _measure_chart(
    table: pd.DataFrame,
    label: str | object,
    measure: str,
    title: str,
    y_title: str,
    color: str,
) -> ChartSeries | None:
    plotted = _points(table, label, measure)
    if plotted is None:
        return None
    labels, values = plotted
    return ChartSeries(
        title=title,
        kind="bar",
        x=tuple(reversed(labels)),
        y=tuple(reversed(values)),
        x_title=y_title,
        y_title=y_title,
        color=color,
        hover=tuple("" for _ in labels),
        note=None,
        y_format="currency" if measure in {"sales", "profit"} else "number",
    )


def _share_chart(table: pd.DataFrame, label: str | object, measure: str, title: str, y_title: str) -> ChartSeries | None:
    plotted = _points(table, label, measure)
    if plotted is None:
        return None
    labels, values = plotted
    return ChartSeries(
        title=title,
        kind="column",
        x=tuple(labels),
        y=tuple(values),
        x_title="Category" if measure != "profit_margin" or not _is_subcategory(table) else "Subcategory",
        y_title=y_title,
        color="#1F6FEB",
        hover=tuple("" for _ in labels),
        note=(
            f"{PROFIT_MARGIN_DEFINITION} A category with no recorded sales has no contribution or margin."
            if measure == "profit_margin"
            else "A category with no recorded sales has no contribution or margin."
            if measure == "sales_share"
            else None
        ),
        y_format="percent",
    )


def _points(
    table: pd.DataFrame,
    label: str | object,
    measure: str,
) -> tuple[list[str], list[float]] | None:
    if table.empty or measure not in table.columns:
        return None
    labels: list[str] = []
    values: list[float] = []
    for row in table.to_dict(orient="records"):
        value = row.get(measure)
        if value is None or pd.isna(value):
            continue
        text = label(row) if callable(label) else row.get(str(label))
        if text is None or pd.isna(text):
            continue
        labels.append(str(text))
        values.append(float(value))
    if not labels:
        return None
    return labels, values


def _is_subcategory(table: pd.DataFrame) -> bool:
    return "sub_category" in table.columns


def _subcategory_label(row: dict[str, object]) -> object:
    sub = row.get("sub_category")
    if sub is None or pd.isna(sub):
        return pd.NA
    category = row.get("category")
    if category is None or pd.isna(category):
        return str(sub)
    return f"{category} / {sub}"


def _ranked_subcategories(table: pd.DataFrame, limit: int, *, bottom: bool) -> ChartSeries | None:
    if table.empty or "sales" not in table.columns:
        return None
    measure = "profit" if bottom and "profit" in table.columns else "sales"
    ranked = table.loc[table[measure].notna()].sort_values(measure, ascending=bottom, kind="mergesort")
    shown = ranked.head(limit)
    title = "Lowest-profit subcategories" if measure == "profit" else ("Lowest-sales subcategories" if bottom else "Highest-sales subcategories")
    return _measure_chart(shown, _subcategory_label, measure, title, "Profit" if measure == "profit" else "Sales", "#16345C" if bottom else "#1F6FEB")


def _product_chart(table: pd.DataFrame, measure: str, title: str, y_title: str) -> ChartSeries | None:
    if table.empty or measure not in table.columns:
        return None
    labels: list[str] = []
    values: list[float] = []
    for row in table.to_dict(orient="records"):
        value = row.get(measure)
        if value is None or pd.isna(value):
            continue
        labels.append(_product_label(row))
        values.append(float(value))
    if not labels:
        return None
    conflicted = any(_flag(row.get("name_conflict")) for row in table.to_dict(orient="records"))
    return ChartSeries(
        title=title,
        kind="bar",
        x=tuple(reversed(labels)),
        y=tuple(reversed(values)),
        x_title="Product",
        y_title=y_title,
        color="#16345C" if measure == "profit" else "#1F6FEB",
        hover=tuple("" for _ in labels),
        note="A product id with more than one name is labeled with the id. The names were not combined." if conflicted else None,
        y_format="currency" if measure in {"sales", "profit"} else "number",
    )


def _product_label(row: dict[str, object]) -> str:
    conflict = row.get("name_conflict")
    name = row.get("product_name")
    product_id = row.get("product_id")
    if name is not None and not pd.isna(name) and not _flag(conflict):
        return str(name)
    if product_id is not None and not pd.isna(product_id):
        return str(product_id)
    return str(name)


def _pareto_chart(table: pd.DataFrame) -> ChartSeries | None:
    if table.empty or "cumulative_sales_share" not in table.columns:
        return None
    labels: list[str] = []
    values: list[float] = []
    hover: list[str] = []
    for position, row in enumerate(table.to_dict(orient="records"), start=1):
        cumulative = row.get("cumulative_sales_share")
        if cumulative is None or pd.isna(cumulative):
            continue
        share = row.get("sales_share")
        share_text = "unavailable" if share is None or pd.isna(share) else f"{float(share):.1%}"
        labels.append(str(position))
        values.append(float(cumulative))
        hover.append(f"{_product_label(row)} | Sales contribution: {share_text}")
    if not labels:
        return None
    return ChartSeries(
        title="Cumulative sales contribution",
        kind="line",
        x=tuple(labels),
        y=tuple(values),
        x_title="Sales rank",
        y_title="Cumulative sales contribution",
        color="#1F6FEB",
        hover=tuple(hover),
        note=(
            "This line is cumulative sales contribution in sales-rank order. "
            "It is not profit contribution."
        ),
        y_format="percent",
    )


def _pareto_note(table: pd.DataFrame, threshold: float) -> str:
    reached = _products_to_threshold(table, threshold)
    percent = f"{threshold:.0%}"
    if reached is None:
        return (
            f"Cumulative sales contribution is not profit contribution. "
            f"The {percent} sales concentration count is unavailable because sales contribution is undefined."
        )
    product_word = "product" if reached == 1 else "products"
    return (
        f"{reached} {product_word} account for at least {percent} of sales. "
        "Cumulative sales contribution is not profit contribution."
    )


def _products_to_threshold(table: pd.DataFrame, threshold: float) -> int | None:
    if table.empty or "cumulative_sales_share" not in table.columns:
        return None
    shares = table["cumulative_sales_share"]
    if not shares.notna().any():
        return None
    reached = shares.ge(threshold).fillna(False)
    if not bool(reached.any()):
        return int(shares.notna().sum())
    return int(reached.to_numpy().nonzero()[0][0]) + 1


def _conflict_note(table: pd.DataFrame, has_identity: bool) -> str:
    if not has_identity:
        return "Product identity conflicts need both product_id and product_name."
    if table.empty:
        return "No product id is recorded with more than one product name."
    count = int(table["product_id"].nunique())
    noun = "product id has" if count == 1 else "product ids have"
    return f"{count} {noun} more than one product name. The names are listed and were not merged."


def _flag(value: object) -> bool:
    if value is None or pd.isna(value):
        return False
    return bool(value)


def _empty() -> pd.DataFrame:
    return pd.DataFrame()
