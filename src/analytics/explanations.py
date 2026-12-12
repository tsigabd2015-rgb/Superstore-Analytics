"""Explanatory readings for a filtered canonical order-line table.

Each reading has three parts:

- facts: what the selected rows show
- meanings: how to read those figures, without a causal claim
- investigations: follow-up questions the figures support

The functions call the existing analytics modules. They do not read files,
modify the caller's frame, or test statistical significance. A comparison is
withheld when a group has fewer lines than ``ExplanationThresholds.min_group_lines``
or when a denominator is missing or zero.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import pandas as pd

from src.analytics.aggregates import format_currency, grouped_profit_margin, summarise_lines
from src.analytics.customers import customer_overview
from src.analytics.discounts import (
    DEFAULT_DISCOUNT_BANDS,
    DiscountBand,
    discount_band_performance,
    discount_by_customer_segment,
    discount_by_product,
)
from src.analytics.input import AnalyticsDataError
from src.analytics.products import category_performance, loss_making_products, product_performance, subcategory_performance
from src.analytics.regions import city_performance, country_performance, regional_performance, state_performance
from src.analytics.sales import sales_by_period, sales_by_segment, sales_growth
from src.analytics.shipping import shipping_mode_performance, shipping_overview

_REGION_LOADERS = {
    "country": country_performance,
    "region": regional_performance,
    "state": state_performance,
    "city": city_performance,
}
_OBSERVATION = "This describes the selected lines. It does not identify a cause."
_DISCOUNT_OBSERVATION = "These figures describe the selected lines. They do not show that a discount caused the profit."
_DURATION_OBSERVATION = (
    "Order-to-shipment duration is the number of calendar days from order date to ship date. "
    "It is not a delivery time, and it does not measure delivery performance."
)
_NAME_LIMIT = 3


@dataclass(frozen=True)
class ExplanationThresholds:
    """Display rules for comparisons.

    These cutoffs decide which sentences are shown. They are not a
    significance test and they do not estimate a probability.

    ``min_group_lines`` is the smallest line count used for a comparison
    between groups or periods. A direct total can still be stated below that
    count, with the line count included.

    ``material_sales_share`` is the sales share a group must reach before a
    margin gap is offered for investigation. ``0.15`` means 15 percent of
    selected sales.

    ``margin_gap`` is how far a group's margin must sit below the selection
    margin, in ratio points. ``0.05`` means 5 percentage points.

    ``large_change`` is the absolute period-over-period sales change that is
    described as large. ``0.25`` means 25 percent. The previous period must
    have sales above zero, and both periods must meet ``min_group_lines``.

    ``concentration_share`` is the cumulative sales share used when counting
    how many products account for that portion of sales.
    """

    min_group_lines: int = 5
    material_sales_share: float = 0.15
    margin_gap: float = 0.05
    large_change: float = 0.25
    concentration_share: float = 0.80
    min_products_for_concentration: int = 5


DEFAULT_THRESHOLDS = ExplanationThresholds()


@dataclass(frozen=True)
class Explanation:
    """Three readings for one filtered selection."""

    facts: tuple[str, ...]
    meanings: tuple[str, ...]
    investigations: tuple[str, ...]

    @property
    def empty(self) -> bool:
        """Return whether every reading is empty."""
        return not self.facts and not self.meanings and not self.investigations


EMPTY_EXPLANATION = Explanation((), (), ())


def explain_overview(
    frame: pd.DataFrame,
    *,
    thresholds: ExplanationThresholds = DEFAULT_THRESHOLDS,
) -> Explanation:
    """Read sales, profit, category leadership, and region leadership."""
    facts: list[str] = []
    meanings: list[str] = []
    investigations: list[str] = []
    if frame.empty:
        return EMPTY_EXPLANATION
    totals = summarise_lines(frame)
    _append_totals(facts, meanings, totals, len(frame), thresholds)
    categories = _table(_call(category_performance, frame))
    _leaders(facts, meanings, investigations, categories, "category", "category", totals, thresholds)
    regions = _table(_call(regional_performance, frame))
    _leaders(facts, meanings, investigations, regions, "region", "region", totals, thresholds)
    return _reading(facts, meanings, investigations)


def explain_products(
    frame: pd.DataFrame,
    *,
    thresholds: ExplanationThresholds = DEFAULT_THRESHOLDS,
) -> Explanation:
    """Read category margins, loss-making products, and sales concentration."""
    facts: list[str] = []
    meanings: list[str] = []
    investigations: list[str] = []
    if frame.empty:
        return EMPTY_EXPLANATION
    totals = summarise_lines(frame)
    _append_totals(facts, meanings, totals, len(frame), thresholds)
    categories = _table(_call(category_performance, frame))
    _weak_margins(facts, meanings, investigations, categories, "category", "category", totals, thresholds)
    subcategories = _table(_call(subcategory_performance, frame))
    _negative_groups(facts, investigations, subcategories, "sub_category", "sub-category", thresholds)
    products = _table(_call(product_performance, frame))
    losses = _call(loss_making_products, frame)
    _negative_products(facts, investigations, losses if isinstance(losses, pd.DataFrame) else None, thresholds)
    _concentration(facts, meanings, products, thresholds)
    return _reading(facts, meanings, investigations)


def explain_discounts(
    frame: pd.DataFrame,
    bands: tuple[DiscountBand, ...] = DEFAULT_DISCOUNT_BANDS,
    *,
    thresholds: ExplanationThresholds = DEFAULT_THRESHOLDS,
) -> Explanation:
    """Read discount bands. A band difference is not treated as a cause."""
    facts: list[str] = []
    meanings: list[str] = []
    investigations: list[str] = []
    if frame.empty or "discount" not in frame.columns:
        return EMPTY_EXPLANATION
    grouped = _call(lambda current: discount_band_performance(current, bands), frame)
    table = _table(grouped)
    if table.empty or "discount_band" not in table.columns:
        return EMPTY_EXPLANATION
    reliable = _named_rows(table, "discount_band")
    reliable = [row for row in reliable if _count(row.get("line_count")) >= thresholds.min_group_lines]
    thin = [
        row
        for row in _named_rows(table, "discount_band")
        if 0 < _count(row.get("line_count")) < thresholds.min_group_lines
    ]
    for row in reliable:
        sales = _number(row.get("sales"))
        text = f"{row['label']} covers {_count(row.get('line_count')):,} lines"
        if sales is not None:
            text += f" and {format_currency(sales)} of sales"
        facts.append(text + ".")
    if thin:
        meanings.append(
            f"{len(thin)} discount band{'s' if len(thin) != 1 else ''} "
            f"{'have' if len(thin) != 1 else 'has'} fewer than {thresholds.min_group_lines} lines, "
            "so those bands are left out of the comparison."
        )
    comparable = [row for row in reliable if _number(row.get("profit_margin")) is not None and _number(row.get("sales")) not in (None, 0)]
    if len(comparable) >= 2:
        ordered = sorted(comparable, key=lambda row: (_number(row["profit_margin"]) or 0, str(row["label"])))
        low = ordered[0]
        high = ordered[-1]
        if low["label"] != high["label"]:
            facts.append(
                f"Among bands with at least {thresholds.min_group_lines} lines, "
                f"{low['label']} has the lower recorded margin at {_percent(_number(low['profit_margin']))} "
                f"and {high['label']} has the higher recorded margin at {_percent(_number(high['profit_margin']))}."
            )
            meanings.append(_DISCOUNT_OBSERVATION)
            investigations.append(
                f"Review the products, categories, and segments inside {low['label']} "
                "and compare them with bands that show a higher recorded margin. "
                "This is a follow-up question, not evidence that the discount rate produced the margin."
            )
    elif "profit" not in frame.columns:
        meanings.append("Profit was not recorded, so discount bands are not compared on margin. Profit is not calculated from cost.")
    elif reliable:
        meanings.append("Fewer than two discount bands have enough lines and a defined margin for a comparison.")
    _discount_segments(facts, meanings, investigations, frame, thresholds)
    _discount_products(facts, meanings, investigations, frame, thresholds)
    return _reading(facts, meanings, investigations)


def explain_sales(
    frame: pd.DataFrame,
    *,
    period: str = "month",
    thresholds: ExplanationThresholds = DEFAULT_THRESHOLDS,
) -> Explanation:
    """Read high and low periods and large period-over-period sales changes."""
    facts: list[str] = []
    meanings: list[str] = []
    investigations: list[str] = []
    if frame.empty or "order_date" not in frame.columns or "sales" not in frame.columns:
        return EMPTY_EXPLANATION
    periods = _call(lambda current: sales_by_period(current, period=period), frame)
    if not isinstance(periods, pd.DataFrame) or periods.empty:
        return EMPTY_EXPLANATION
    dated = periods.loc[periods["period"].astype("string").ne("Undated")].copy()
    counts = {
        str(row.period): _count(row.line_count)
        for row in dated.itertuples(index=False)
        if _number(getattr(row, "sales", None)) is not None
    }
    ranked = [
        row
        for row in dated.itertuples(index=False)
        if _number(getattr(row, "sales", None)) is not None
    ]
    if len(ranked) >= 2:
        highest = max(ranked, key=lambda row: (_number(row.sales) or 0, str(row.period)))
        lowest = min(ranked, key=lambda row: (_number(row.sales) or 0, str(row.period)))
        if str(highest.period) != str(lowest.period):
            facts.append(
                f"{highest.period} has the highest {period} sales at {format_currency(_number(highest.sales) or 0)} "
                f"from {_count(highest.line_count):,} lines, and {lowest.period} has the lowest at "
                f"{format_currency(_number(lowest.sales) or 0)} from {_count(lowest.line_count):,} lines."
            )
    growth = _call(lambda current: sales_growth(current, period=period), frame)
    if isinstance(growth, pd.DataFrame) and not growth.empty and "growth" in growth.columns:
        changes = []
        for row in growth.itertuples(index=False):
            ratio = _number(getattr(row, "growth", None))
            if ratio is None or abs(ratio) < thresholds.large_change:
                continue
            current_lines = counts.get(str(row.period), 0)
            previous_lines = counts.get(str(row.previous_period), 0)
            previous_sales = _number(getattr(row, "previous_sales", None))
            if previous_sales is None or previous_sales == 0:
                continue
            if current_lines < thresholds.min_group_lines or previous_lines < thresholds.min_group_lines:
                continue
            changes.append(row)
        if changes:
            latest = changes[-1]
            direction = "higher" if (_number(latest.growth) or 0) > 0 else "lower"
            facts.append(
                f"{latest.period} sales are {abs(_number(latest.growth) or 0):.1%} {direction} than {latest.previous_period}."
            )
            meanings.append(
                f"A change of at least {thresholds.large_change:.0%} is described as large under the display rule. "
                "Both periods have at least "
                f"{thresholds.min_group_lines} lines, and the previous period's sales are above zero. {_OBSERVATION}"
            )
            if bool(getattr(latest, "incomplete", False)):
                meanings.append("One of those periods does not cover its full calendar span, so the change uses the recorded days only.")
            investigations.append(
                f"Review what changed between {latest.previous_period} and {latest.period}, including category mix, "
                "discount, and region. The size of the change does not identify the cause."
            )
        else:
            meanings.append(
                "No period-over-period sales change meets the display rule: "
                f"at least {thresholds.large_change:.0%} and at least {thresholds.min_group_lines} lines in both periods, "
                "with previous sales above zero."
            )
    totals = summarise_lines(frame)
    if totals.profit_total is not None and totals.profit_margin is not None:
        meanings.append(
            "Profit margin is calculated using only lines with both recorded profit and recorded sales. "
            "Lines missing either value remain included in sales totals but are excluded from the margin calculation. "
            "It is not an average of line margins."
        )
    _append_group_reading(facts, meanings, investigations, frame, regional_performance, "region", thresholds)
    _append_group_reading(facts, meanings, investigations, frame, category_performance, "category", thresholds)
    _append_group_reading(facts, meanings, investigations, frame, sales_by_segment, "segment", thresholds)
    return _reading(facts, meanings, investigations)


def explain_customers(
    frame: pd.DataFrame,
    *,
    overview: object | None = None,
    thresholds: ExplanationThresholds = DEFAULT_THRESHOLDS,
) -> Explanation:
    """Read recorded customer segments and repeat purchasing.

    ``overview`` can be the ``customer_overview`` result the page already
    calculated. When it is omitted, that result is calculated here.
    """
    facts: list[str] = []
    meanings: list[str] = []
    investigations: list[str] = []
    if frame.empty:
        return EMPTY_EXPLANATION
    if overview is None:
        overview = _call(customer_overview, frame)
    if overview is not None and overview.customer_count:
        facts.append(f"{overview.customer_count:,} identified customers are in this selection.")
        if overview.repeat_customer_share is not None and overview.repeat_customer_count is not None:
            facts.append(
                f"{overview.repeat_customer_count:,} of them ({overview.repeat_customer_share:.1%}) have more than one order."
            )
            if overview.customer_count < thresholds.min_group_lines:
                meanings.append(
                    f"Repeat purchase is stated as a count. Comparisons need at least {thresholds.min_group_lines} customers."
                )
            else:
                meanings.append("Repeat purchase counts customers with more than one order in this selection. It is not a forecast of future orders.")
    if "segment" in frame.columns and "sales" in frame.columns:
        grouped = _group_lines(frame, "segment")
        names = _named_rows(grouped, "segment")
        reliable = [row for row in names if _count(row.get("line_count")) >= thresholds.min_group_lines]
        if len(names) == 1:
            facts.append(f"The recorded customer segment in this selection is {names[0]['label']}.")
        elif len(reliable) >= 2:
            totals = summarise_lines(frame)
            lead = max(reliable, key=lambda row: (_number(row.get("sales")) or 0, str(row["label"])))
            share = _share(_number(lead.get("sales")), totals.sales_total)
            sentence = f"{lead['label']} has the highest recorded-segment sales at {format_currency(_number(lead.get('sales')) or 0)}"
            if share is not None:
                sentence += f", {share:.1%} of selected sales"
            facts.append(sentence + ".")
            meanings.append("Recorded segment is the segment column on the order line. It is not an RFM label and not a predicted segment.")
            _weak_margins(facts, meanings, investigations, grouped, "segment", "segment", totals, thresholds)
        elif names:
            meanings.append(
                f"Recorded segments have fewer than {thresholds.min_group_lines} lines, so their sales and profit are not compared."
            )
    return _reading(facts, meanings, investigations)


def explain_regions(
    frame: pd.DataFrame,
    *,
    level: str = "region",
    thresholds: ExplanationThresholds = DEFAULT_THRESHOLDS,
) -> Explanation:
    """Read sales and profit differences for the selected geographic level.

    Region, state, and city are also read when those columns are present and
    are not the selected level. A location with fewer than
    ``min_group_lines`` is not treated as underperforming.
    """
    facts: list[str] = []
    meanings: list[str] = []
    investigations: list[str] = []
    if frame.empty:
        return EMPTY_EXPLANATION
    totals = summarise_lines(frame)
    _explain_geographic_level(facts, meanings, investigations, frame, level, totals, thresholds)
    for extra in ("region", "state", "city"):
        if extra == level or extra not in frame.columns:
            continue
        _explain_geographic_level(facts, meanings, investigations, frame, extra, totals, thresholds)
    if any("negative recorded profit" in item for item in facts):
        meanings.append(
            "Negative recorded profit is a total below zero. It is not the same as a positive margin that sits below the selection."
        )
        meanings.append(_OBSERVATION)
    return _reading(facts, meanings, investigations)


def _explain_geographic_level(
    facts: list[str],
    meanings: list[str],
    investigations: list[str],
    frame: pd.DataFrame,
    level: str,
    totals: object,
    thresholds: ExplanationThresholds,
) -> None:
    loader = _REGION_LOADERS.get(level, regional_performance)
    grouped = _call(loader, frame)
    table = _table(grouped)
    if table.empty:
        return
    keys = tuple(str(name) for name in getattr(grouped, "grouping", ()) if str(name) in table.columns)
    label_column = keys[-1] if keys else level
    labeled = _labeled_rows(table, keys or (label_column,))
    if not labeled:
        return
    reliable = [row for row in labeled if _count(row.get("line_count")) >= thresholds.min_group_lines]
    thin = [row for row in labeled if 0 < _count(row.get("line_count")) < thresholds.min_group_lines]
    if thin:
        meanings.append(
            f"{len(thin)} {level} location{'s' if len(thin) != 1 else ''} "
            f"{'have' if len(thin) != 1 else 'has'} fewer than {thresholds.min_group_lines} lines, "
            "so those locations are not treated as underperforming."
        )
    lead = max(labeled, key=lambda row: (_number(row.get("sales")) or 0, str(row["label"])))
    if _number(lead.get("sales")) is not None:
        facts.append(
            f"{lead['label']} has the highest {level} sales at {format_currency(_number(lead.get('sales')) or 0)} "
            f"from {_count(lead.get('line_count')):,} lines."
        )
    positive = [
        row
        for row in reliable
        if _number(row.get("profit")) is None or (_number(row.get("profit")) or 0) >= 0
    ]
    _weak_margins(facts, meanings, investigations, _as_label_table(positive), "label", level, totals, thresholds)
    _negative_groups(facts, investigations, _as_label_table(reliable), "label", level, thresholds)


def explain_shipping(
    frame: pd.DataFrame,
    *,
    thresholds: ExplanationThresholds = DEFAULT_THRESHOLDS,
) -> Explanation:
    """Read ship-mode mix and order-to-shipment duration."""
    facts: list[str] = []
    meanings: list[str] = []
    investigations: list[str] = []
    if frame.empty:
        return EMPTY_EXPLANATION
    overview = _call(shipping_overview, frame)
    modes = _table(_call(shipping_mode_performance, frame))
    if overview is not None and overview.average_order_duration_days is not None and overview.valid_order_count:
        facts.append(
            f"The average order-to-shipment duration is {overview.average_order_duration_days:.2f} calendar days "
            f"across {overview.valid_order_count:,} orders with one usable duration."
        )
        meanings.append(_DURATION_OBSERVATION)
    if not modes.empty and "ship_mode" in modes.columns:
        rows = _named_rows(modes, "ship_mode")
        reliable = [row for row in rows if _count(row.get("order_count") or row.get("line_count")) >= thresholds.min_group_lines]
        if reliable:
            lead = max(reliable, key=lambda row: (_count(row.get("order_count") or row.get("line_count")), str(row["label"])))
            count = _count(lead.get("order_count") or lead.get("line_count"))
            unit = "orders" if lead.get("order_count") is not None else "lines"
            facts.append(f"{lead['label']} is the most common ship mode in this selection, with {count:,} {unit}.")
            if len(reliable) >= 2 and "profit" in modes.columns:
                _weak_margins(
                    facts,
                    meanings,
                    investigations,
                    modes,
                    "ship_mode",
                    "ship mode",
                    summarise_lines(frame),
                    thresholds,
                )
        elif rows:
            meanings.append(
                f"Ship modes have fewer than {thresholds.min_group_lines} orders, so their mix is not compared."
            )
    if facts and _DURATION_OBSERVATION not in meanings:
        meanings.append(_DURATION_OBSERVATION)
    return _reading(facts, meanings, investigations)


def _discount_segments(
    facts: list[str],
    meanings: list[str],
    investigations: list[str],
    frame: pd.DataFrame,
    thresholds: ExplanationThresholds,
) -> None:
    result = _call(discount_by_customer_segment, frame)
    rows = [
        row
        for row in _named_rows(_table(result), "segment")
        if _count(row.get("line_count")) >= thresholds.min_group_lines
    ]
    if len(rows) < 2:
        return
    averages = [row for row in rows if _number(row.get("average_discount")) is not None]
    if len(averages) >= 2:
        highest = max(averages, key=lambda row: (_number(row.get("average_discount")) or 0, str(row["label"])))
        lowest = min(averages, key=lambda row: (_number(row.get("average_discount")) or 0, str(row["label"])))
        if highest["label"] != lowest["label"]:
            facts.append(
                f"{highest['label']} has the higher average recorded discount at {_number(highest.get('average_discount')):.3f} "
                f"and {lowest['label']} has the lower average at {_number(lowest.get('average_discount')):.3f}."
            )
            meanings.append(
                "Average discount is the unweighted mean of accepted line discounts, including explicit zeros. "
                "Missing and invalid discounts are excluded and are not treated as zero. "
                "The mean is taken over order lines, not over customers or orders. "
                + _DISCOUNT_OBSERVATION
            )
    totals = summarise_lines(frame)
    margins = [
        row
        for row in rows
        if _number(row.get("profit_margin")) is not None and _number(row.get("sales")) not in (None, 0)
    ]
    if totals.profit_margin is not None and totals.sales_total not in (None, 0) and len(margins) >= 2:
        weak = [
            row
            for row in margins
            if (_share(_number(row.get("sales")), totals.sales_total) or 0) >= thresholds.material_sales_share
            and totals.profit_margin - (_number(row.get("profit_margin")) or 0) >= thresholds.margin_gap
        ]
        if weak:
            chosen = min(weak, key=lambda row: (_number(row.get("profit_margin")) or 0, str(row["label"])))
            share = _share(_number(chosen.get("sales")), totals.sales_total)
            facts.append(
                f"{chosen['label']} accounts for {_percent(share)} of selected sales with a recorded margin of "
                f"{_percent(_number(chosen.get('profit_margin')))}, compared with {_percent(totals.profit_margin)} for the selection."
            )
            meanings.append(
                "This is a recorded association between the segment's discount mix and its margin. "
                + _DISCOUNT_OBSERVATION
            )
            investigations.append(
                f"Review the products and discount bands inside {chosen['label']}. "
                "The comparison does not show that the segment's discount rate produced the margin."
            )


def _discount_products(
    facts: list[str],
    meanings: list[str],
    investigations: list[str],
    frame: pd.DataFrame,
    thresholds: ExplanationThresholds,
) -> None:
    result = _call(discount_by_product, frame)
    table = _table(result)
    if table.empty:
        return
    key = "product_id" if "product_id" in table.columns else "product_name" if "product_name" in table.columns else ""
    if not key:
        return
    rows = _named_rows(table, key)
    eligible = [row for row in rows if _count(row.get("line_count")) >= thresholds.min_group_lines]
    thin = [row for row in rows if 0 < _count(row.get("line_count")) < thresholds.min_group_lines]
    if thin:
        meanings.append(
            f"{len(thin)} product{'s' if len(thin) != 1 else ''} "
            f"{'have' if len(thin) != 1 else 'has'} fewer than {thresholds.min_group_lines} lines, "
            "so those products are left out of the discount comparison."
        )
    averages = [row for row in eligible if _number(row.get("average_discount")) is not None]
    if averages:
        highest = max(averages, key=lambda row: (_number(row.get("average_discount")) or 0, str(row["label"])))
        facts.append(
            f"{_product_label(highest)} has the highest average recorded discount among products with at least "
            f"{thresholds.min_group_lines} lines, at {_number(highest.get('average_discount')):.3f}."
        )
        meanings.append(
            "Product average discount uses the same line-level mean as the segment comparison. "
            "A product id with conflicting names is not given one display name. "
            + _DISCOUNT_OBSERVATION
        )
    totals = summarise_lines(frame)
    if totals.profit_margin is not None and totals.sales_total not in (None, 0):
        weak = [
            row
            for row in eligible
            if _number(row.get("profit_margin")) is not None
            and _number(row.get("sales")) not in (None, 0)
            and totals.profit_margin - (_number(row.get("profit_margin")) or 0) >= thresholds.margin_gap
        ]
        if weak:
            chosen = max(weak, key=lambda row: (_number(row.get("sales")) or 0, str(row["label"])))
            facts.append(
                f"{_product_label(chosen)} has {format_currency(_number(chosen.get('sales')) or 0)} of sales "
                f"and a recorded margin of {_percent(_number(chosen.get('profit_margin')))}, "
                f"at least {thresholds.margin_gap:.0%} below the selection margin of {_percent(totals.profit_margin)}."
            )
            investigations.append(
                f"Review the discount rates recorded on {_product_label(chosen)}. "
                "The lower margin is a recorded association. It is not evidence that the discount rate produced the profit."
            )
    losses = [
        row
        for row in eligible
        if _number(row.get("profit")) is not None and (_number(row.get("profit")) or 0) < 0
    ]
    if losses:
        names = ", ".join(_product_label(row) for row in losses[:_NAME_LIMIT])
        facts.append(
            f"{len(losses)} product{'s' if len(losses) != 1 else ''} with at least {thresholds.min_group_lines} lines "
            f"{'have' if len(losses) != 1 else 'has'} negative recorded profit. Examples: {names}."
        )
        investigations.append(
            f"Review products with negative recorded profit, starting with {names}. "
            "Negative profit is the sum of recorded line profit. It does not by itself show why the result occurred."
        )


def _product_label(row: dict[str, object]) -> str:
    name = row.get("product_name")
    if name is not None and not _missing(name) and not bool(row.get("name_conflict")):
        return f"{name} ({row['label']})" if str(name) != str(row["label"]) else str(row["label"])
    return str(row["label"])


def _append_group_reading(
    facts: list[str],
    meanings: list[str],
    investigations: list[str],
    frame: pd.DataFrame,
    loader: Callable[[pd.DataFrame], object],
    noun: str,
    thresholds: ExplanationThresholds,
) -> None:
    result = _call(loader, frame)
    if result is None:
        return
    keys = tuple(getattr(result, "grouping", ()) or ())
    labeled = _as_label_table(_labeled_rows(_table(result), keys))
    if labeled.empty:
        return
    totals = summarise_lines(frame)
    _leaders(facts, meanings, investigations, labeled, "label", noun, totals, thresholds)
    _negative_groups(facts, investigations, labeled, "label", noun, thresholds)


def _append_totals(facts: list[str], meanings: list[str], totals: object, line_count: int, thresholds: ExplanationThresholds) -> None:
    sales = totals.sales_total
    profit = totals.profit_total
    if sales is not None:
        facts.append(f"Selected sales are {format_currency(sales)} across {line_count:,} order lines.")
    if profit is not None and totals.profit_margin is not None:
        facts.append(f"Selected profit is {format_currency(profit)}, a margin of {totals.profit_margin:.1%}.")
        meanings.append(
            "Profit margin is calculated using only lines with both recorded profit and recorded sales. "
            "Lines missing either value remain included in sales totals but are excluded from the margin calculation. "
            "It is not an average of line margins."
        )
    elif profit is None and sales is not None:
        meanings.append("Profit was not recorded, so margin and loss are omitted. Profit is not calculated from cost.")
    elif totals.margin_note:
        meanings.append(totals.margin_note)
    if 0 < line_count < thresholds.min_group_lines:
        meanings.append(
            f"This selection has {line_count:,} lines, below the {thresholds.min_group_lines}-line minimum used for comparisons."
        )


def _leaders(
    facts: list[str],
    meanings: list[str],
    investigations: list[str],
    table: pd.DataFrame,
    column: str,
    noun: str,
    totals: object,
    thresholds: ExplanationThresholds,
) -> None:
    rows = _named_rows(table, column)
    if not rows:
        return
    sales_lead = max(rows, key=lambda row: (_number(row.get("sales")) or 0, str(row["label"])))
    if _number(sales_lead.get("sales")) is None:
        return
    facts.append(
        f"{sales_lead['label']} has the highest {noun} sales at {format_currency(_number(sales_lead.get('sales')) or 0)} "
        f"from {_count(sales_lead.get('line_count')):,} lines."
    )
    if "profit" in table.columns and any(_number(row.get("profit")) is not None for row in rows):
        profit_lead = max(rows, key=lambda row: (_number(row.get("profit")) or 0, str(row["label"])))
        if profit_lead["label"] == sales_lead["label"]:
            meanings.append(f"The {noun} that leads sales also leads recorded profit in this selection.")
        else:
            facts.append(
                f"{profit_lead['label']} has the highest {noun} profit at {format_currency(_number(profit_lead.get('profit')) or 0)}."
            )
            meanings.append(f"The {noun} with the highest sales is not the {noun} with the highest recorded profit.")
    _weak_margins(facts, meanings, investigations, table, column, noun, totals, thresholds)


def _weak_margins(
    facts: list[str],
    meanings: list[str],
    investigations: list[str],
    table: pd.DataFrame,
    column: str,
    noun: str,
    totals: object,
    thresholds: ExplanationThresholds,
) -> None:
    if table.empty or column not in table.columns or "profit_margin" not in table.columns:
        return
    overall = totals.profit_margin
    if overall is None or totals.sales_total in (None, 0):
        return
    gaps = []
    for row in _named_rows(table, column):
        lines = _count(row.get("line_count"))
        margin = _number(row.get("profit_margin"))
        sales = _number(row.get("sales"))
        share = _share(sales, totals.sales_total)
        if lines < thresholds.min_group_lines or margin is None or share is None:
            continue
        if share >= thresholds.material_sales_share and overall - margin >= thresholds.margin_gap:
            gaps.append((row, margin, share))
    if not gaps:
        return
    gaps.sort(key=lambda item: (item[1], item[0]["label"]))
    row, margin, share = gaps[0]
    facts.append(
        f"{row['label']} accounts for {share:.1%} of selected sales with a recorded margin of {margin:.1%}, "
        f"compared with {overall:.1%} for the selection."
    )
    meanings.append(
        f"The margin gap is at least {thresholds.margin_gap:.0%} and the sales share is at least "
        f"{thresholds.material_sales_share:.0%}. {_OBSERVATION}"
    )
    investigations.append(
        f"Investigate why {row['label']} combines substantial sales with a lower recorded margin than the selection. "
        f"Review mix, discount, and the recorded profit for that {noun}."
    )


def _negative_groups(
    facts: list[str],
    investigations: list[str],
    table: pd.DataFrame,
    column: str,
    noun: str,
    thresholds: ExplanationThresholds,
) -> None:
    if table.empty or column not in table.columns or "profit" not in table.columns:
        return
    losses = [
        row
        for row in _named_rows(table, column)
        if _number(row.get("profit")) is not None and (_number(row.get("profit")) or 0) < 0
    ]
    if not losses:
        return
    listed = [row for row in losses if _count(row.get("line_count")) >= thresholds.min_group_lines]
    pool = listed or losses
    names = ", ".join(str(row["label"]) for row in pool[:_NAME_LIMIT])
    extra = len(pool) - _NAME_LIMIT
    suffix = f" and {extra} more" if extra > 0 else ""
    facts.append(f"{len(losses)} {noun} entries have negative recorded profit. Examples: {names}{suffix}.")
    if listed:
        investigations.append(
            f"Review {noun} entries with negative recorded profit, starting with {names}. "
            "Negative profit is the sum of recorded line profit. It does not by itself show why the result occurred."
        )
    else:
        investigations.append(
            f"{len(losses)} {noun} entries show negative recorded profit, "
            f"each from fewer than {thresholds.min_group_lines} lines. Treat that list as a check, not a stable comparison."
        )


def _negative_products(
    facts: list[str],
    investigations: list[str],
    table: pd.DataFrame | None,
    thresholds: ExplanationThresholds,
) -> None:
    if table is None or table.empty:
        return
    if "product_name" not in table.columns and "product_id" not in table.columns:
        return
    labeled = table.copy()
    labeled["explanation_label"] = [
        _loss_product_label(row) for row in labeled.to_dict(orient="records")
    ]
    _negative_groups(facts, investigations, labeled, "explanation_label", "product", thresholds)


def _loss_product_label(row: dict[str, object]) -> str:
    """Prefer the product name, then the product id, so unnamed losses stay in the count."""
    name = row.get("product_name")
    if name is not None and not _missing(name):
        return str(name)
    product_id = row.get("product_id")
    if product_id is not None and not _missing(product_id):
        return str(product_id)
    return "Unlabelled product"


def _concentration(facts: list[str], meanings: list[str], table: pd.DataFrame, thresholds: ExplanationThresholds) -> None:
    if table.empty or "cumulative_sales_share" not in table.columns:
        return
    ranked = table.loc[table["cumulative_sales_share"].notna()].copy()
    if len(ranked) < thresholds.min_products_for_concentration:
        return
    sort_column = "sales_rank" if "sales_rank" in ranked.columns else "cumulative_sales_share"
    ordered = ranked.sort_values(sort_column, kind="mergesort")
    position = int(ordered["cumulative_sales_share"].searchsorted(thresholds.concentration_share, side="left"))
    if position >= len(ordered):
        return
    count = position + 1
    facts.append(
        f"{count:,} products account for at least {thresholds.concentration_share:.0%} of selected sales."
    )
    meanings.append("Concentration uses the cumulative share of products ranked by recorded sales. It does not rank importance beyond that share.")


def _group_lines(frame: pd.DataFrame, column: str) -> pd.DataFrame:
    named = frame.loc[frame[column].notna()].copy()
    if named.empty or "sales" not in named.columns:
        return pd.DataFrame(columns=[column, "line_count", "sales"])
    grouped = named.groupby(column, sort=False, dropna=True)
    table = grouped.size().rename("line_count").to_frame()
    table["sales"] = grouped["sales"].sum(min_count=1)
    if "profit" in named.columns:
        table["profit"] = grouped["profit"].sum(min_count=1)
        table["profit_margin"] = grouped_profit_margin(named, (column,), table.index)
    return table.reset_index()


def _labeled_rows(table: pd.DataFrame, keys: tuple[str, ...]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for record in table.to_dict(orient="records"):
        parts = []
        for key in keys:
            value = record.get(key)
            if value is None or _missing(value):
                continue
            parts.append(str(value))
        if not parts:
            continue
        record["label"] = ", ".join(parts)
        rows.append(record)
    return rows


def _as_label_table(rows: list[dict[str, object]]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows)


def _named_rows(table: pd.DataFrame, column: str) -> list[dict[str, object]]:
    if table.empty or column not in table.columns:
        return []
    rows = []
    for record in table.to_dict(orient="records"):
        value = record.get(column)
        if value is None or _missing(value):
            continue
        record["label"] = str(value)
        rows.append(record)
    return rows


def _table(result: object) -> pd.DataFrame:
    if isinstance(result, pd.DataFrame):
        return result
    table = getattr(result, "table", None)
    if isinstance(table, pd.DataFrame):
        return table
    return pd.DataFrame()


def _call(function: Callable[[pd.DataFrame], object], frame: pd.DataFrame) -> object | None:
    try:
        return function(frame)
    except AnalyticsDataError:
        return None


def _reading(facts: list[str], meanings: list[str], investigations: list[str]) -> Explanation:
    if not facts and not meanings and not investigations:
        return EMPTY_EXPLANATION
    return Explanation(tuple(facts), tuple(meanings), tuple(investigations))


def _share(part: float | None, whole: float | None) -> float | None:
    if part is None or whole is None or whole == 0:
        return None
    return part / whole


def _percent(value: float | None) -> str:
    if value is None:
        return "unavailable"
    return f"{value:.1%}"


def _count(value: object) -> int:
    number = _number(value)
    if number is None:
        return 0
    return int(number)


def _number(value: object) -> float | None:
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except TypeError:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _missing(value: object) -> bool:
    return _number(value) is None and not isinstance(value, str)
