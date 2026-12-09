"""Exploratory analysis of the cleaned Superstore tables.

Money measures are summed from order lines. Order counts, customer counts,
average order value, and shipping duration use one row per order so multi-line
orders are not counted more than once. Aggregate margin is total profit divided
by total sales. Correlations describe association, not cause.
"""

from __future__ import annotations

import hashlib
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.graph_objs import Figure

from src.analytics.aggregates import format_currency
from src.config import Settings, configure_logging
from src.data.feature_engineering import assign_discount_band

LOGGER = logging.getLogger("superstore.analytics")
CLEANED_FILENAME = "superstore_cleaned.csv"
FEATURES_FILENAME = "superstore_features.csv"
REPORT_NAME = "eda_report.md"
DATE_COLUMNS = ("Order Date", "Ship Date")
ID_COLUMNS = ("Row ID", "Order ID", "Customer ID", "Product ID", "Postal Code")
MONEY_COLUMNS = ("Sales", "Profit", "Quantity", "Discount")
BAND_ORDER = (
    "No Discount",
    "Low",
    "Moderate",
    "High",
    "Very High",
)
MONTH_ORDER = (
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
CORRELATION_COLUMNS = (
    "Discount",
    "Sales",
    "Profit",
    "Quantity",
    "line_margin",
    "shipping_days",
)


def load_analysis_tables(processed_dir: Path, features_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the cleaned and feature CSVs without changing the files.

    Args:
        processed_dir: Directory containing the cleaned CSV.
        features_dir: Directory containing the feature CSV.

    Returns:
        Cleaned lines and feature lines, with dates parsed and postal codes kept
        as text.

    Raises:
        FileNotFoundError: Either analysis file is missing.
    """
    cleaned_path = processed_dir / CLEANED_FILENAME
    features_path = features_dir / FEATURES_FILENAME
    return _read_table(cleaned_path), _read_table(features_path)


def validate_tables(cleaned: pd.DataFrame, features: pd.DataFrame) -> None:
    """Check that the two analysis files describe the same order lines.

    Raises:
        ValueError: The tables disagree or lack fields required for the EDA.
    """
    required = {
        "Row ID",
        "Order ID",
        "Order Date",
        "Customer ID",
        "Product Name",
        "Category",
        "Sub-Category",
        "Segment",
        "Region",
        "State",
        "City",
        "Ship Mode",
        "Sales",
        "Profit",
        "Quantity",
        "Discount",
        "Postal Code",
    }
    feature_required = required | {
        "order_year",
        "order_month",
        "order_month_name",
        "shipping_days",
        "discount_band",
    }
    missing_cleaned = sorted(required - set(cleaned.columns))
    missing_features = sorted(feature_required - set(features.columns))
    if missing_cleaned or missing_features:
        raise ValueError(
            f"Analysis columns are missing. Cleaned={missing_cleaned}; "
            f"features={missing_features}."
        )
    if cleaned.empty or len(cleaned) != len(features):
        raise ValueError(
            f"Row counts differ. Cleaned={len(cleaned):,}; features={len(features):,}."
        )
    if not cleaned["Row ID"].astype(str).equals(features["Row ID"].astype(str)):
        raise ValueError("Row ID values differ between the cleaned and feature tables.")
    for column in MONEY_COLUMNS:
        if not np.allclose(
            cleaned[column].to_numpy(dtype=float),
            features[column].to_numpy(dtype=float),
            equal_nan=True,
        ):
            raise ValueError(f"{column} differs between the cleaned and feature tables.")
    if int(features["Order Date"].isna().sum()) or int(features["Sales"].isna().sum()):
        raise ValueError("Order dates or sales contain missing values.")
    if not features["Postal Code"].astype(str).str.fullmatch(r"\d{5}").all():
        raise ValueError("Postal codes must remain five-digit text.")


def aggregate_margin(profit: pd.Series, sales: pd.Series) -> float:
    """Return total profit divided by total sales.

    Args:
        profit: Profit values at the grain being summarised.
        sales: Sales values at the same grain.

    Returns:
        Aggregate margin.

    Raises:
        ValueError: Total sales are zero.
    """
    total_sales = float(np.sum(sales.to_numpy(dtype=float)))
    if total_sales == 0:
        raise ValueError("Total sales are zero, so aggregate margin is undefined.")
    return float(np.sum(profit.to_numpy(dtype=float))) / total_sales


def build_orders(lines: pd.DataFrame) -> pd.DataFrame:
    """Collapse order lines to one row per Order ID.

    Sales and profit are summed. Customer, date, region, and shipping attributes
    use the first line only after their distinct counts are recorded.

    Args:
        lines: Order-line table. It is not modified.

    Returns:
        One row per order.
    """
    grouped = lines.groupby("Order ID", sort=False)
    return grouped.agg(
        order_date=("Order Date", "min"),
        customer_id=("Customer ID", "first"),
        customer_name=("Customer Name", "first"),
        segment=("Segment", "first"),
        region=("Region", "first"),
        state=("State", "first"),
        city=("City", "first"),
        ship_mode=("Ship Mode", "first"),
        shipping_days=("shipping_days", "median"),
        sales=("Sales", "sum"),
        profit=("Profit", "sum"),
        line_count=("Row ID", "size"),
        order_dates=("Order Date", "nunique"),
        customers=("Customer ID", "nunique"),
        segments=("Segment", "nunique"),
        regions=("Region", "nunique"),
        ship_modes=("Ship Mode", "nunique"),
        ship_day_values=("shipping_days", "nunique"),
    ).reset_index()


def build_customers(orders: pd.DataFrame, reference_date: pd.Timestamp) -> pd.DataFrame:
    """Summarise each customer from the order table.

    Args:
        orders: One row per order.
        reference_date: As-of date used for recency.

    Returns:
        One row per customer, including preliminary RFM measures.
    """
    customers = _customer_activity(orders)
    customers["recency_days"] = (reference_date - customers["last_order"]).dt.days
    customers["frequency"] = customers["orders"]
    customers["monetary"] = customers["sales"]
    customers["r_score"] = quintile_score(customers["recency_days"], higher_is_better=False)
    customers["f_score"] = quintile_score(customers["frequency"], higher_is_better=True)
    customers["m_score"] = quintile_score(customers["monetary"], higher_is_better=True)
    customers["rfm_score"] = customers["r_score"] + customers["f_score"] + customers["m_score"]
    return customers


def _customer_activity(orders: pd.DataFrame) -> pd.DataFrame:
    """Return order counts and value by customer, without RFM scores."""
    customers = orders.groupby("customer_id", sort=False).agg(
        customer_name=("customer_name", "first"),
        orders=("Order ID", "nunique"),
        sales=("sales", "sum"),
        profit=("profit", "sum"),
        first_order=("order_date", "min"),
        last_order=("order_date", "max"),
        name_count=("customer_name", "nunique"),
        segment_count=("segment", "nunique"),
    ).reset_index()
    customers["average_order_value"] = customers["sales"] / customers["orders"]
    customers["repeat_customer"] = customers["orders"] > 1
    return customers


def rfm_reference_date(order_dates: pd.Series) -> pd.Timestamp:
    """Return the day after the latest order date.

    Recency is the number of days from this as-of date back to a customer's
    last order. A customer who ordered on the last observed date has recency 1.

    Args:
        order_dates: Order dates from the order table.

    Returns:
        Reference date at midnight.

    Raises:
        ValueError: No order dates are available.
    """
    if order_dates.dropna().empty:
        raise ValueError("Cannot choose an RFM reference date without order dates.")
    latest = pd.Timestamp(order_dates.max()).normalize()
    return pd.Timestamp(latest) + pd.DateOffset(days=1)


def quintile_score(values: pd.Series, *, higher_is_better: bool) -> pd.Series:
    """Score a measure from 1 to 5, with 5 as the most favorable quintile.

    Ties are broken by first-occurrence rank so every customer receives a score.
    At least five observations are required.

    Args:
        values: One value per customer.
        higher_is_better: When false, smaller values receive the higher score.
            Recency uses false because a more recent customer has fewer days.

    Returns:
        Integer scores aligned to ``values``.

    Raises:
        ValueError: Fewer than five values are supplied.
    """
    if len(values) < 5:
        raise ValueError("RFM quintiles require at least five customers.")
    ranked = values.rank(method="first", ascending=True)
    scores = pd.qcut(ranked, 5, labels=[1, 2, 3, 4, 5]).astype(int)
    if not higher_is_better:
        scores = 6 - scores
    return scores


def yearly_performance(lines: pd.DataFrame) -> pd.DataFrame:
    """Return calendar-year sales, profit, orders, and year-over-year growth.

    A year is complete only when the observed order dates cover 1 January
    through 31 December of that year. Twelve months with orders do not make
    a year complete. Growth is the change from the prior calendar year's
    recorded sales and profit. The first year has no prior year.

    Args:
        lines: Order-line table with ``order_year``, ``order_month``, and ``Order Date``.

    Returns:
        One row per year.
    """
    summary = lines.groupby("order_year", as_index=False).agg(
        sales=("Sales", "sum"),
        profit=("Profit", "sum"),
        orders=("Order ID", "nunique"),
        customers=("Customer ID", "nunique"),
        months=("order_month", "nunique"),
    )
    summary["margin"] = summary["profit"] / summary["sales"]
    first = pd.to_datetime(lines["Order Date"]).min()
    last = pd.to_datetime(lines["Order Date"]).max()

    def _covers_calendar(year: object) -> bool:
        start = pd.Timestamp(int(year), 1, 1)
        end = pd.Timestamp(int(year), 12, 31)
        return bool(first <= start and last >= end)

    summary["complete_year"] = summary["order_year"].map(_covers_calendar)
    summary["Calendar year"] = np.where(
        summary["complete_year"],
        "Complete calendar year",
        "Partial calendar year",
    )
    summary["sales_yoy"] = summary["sales"].pct_change()
    summary["profit_yoy"] = summary["profit"].pct_change()
    return summary


def monthly_performance(lines: pd.DataFrame) -> pd.DataFrame:
    """Return sales and profit by year and month at order-line grain."""
    summary = lines.groupby(
        ["order_year", "order_month", "order_month_name"],
        as_index=False,
    ).agg(
        sales=("Sales", "sum"),
        profit=("Profit", "sum"),
        orders=("Order ID", "nunique"),
    )
    summary["margin"] = summary["profit"] / summary["sales"]
    return summary.sort_values(["order_year", "order_month"])


def product_performance(lines: pd.DataFrame) -> pd.DataFrame:
    """Return sales, profit, and aggregate margin by cleaned product name."""
    summary = lines.groupby("Product Name", as_index=False).agg(
        sales=("Sales", "sum"),
        profit=("Profit", "sum"),
        quantity=("Quantity", "sum"),
        lines=("Row ID", "size"),
        orders=("Order ID", "nunique"),
    )
    summary["margin"] = np.where(
        summary["sales"].eq(0),
        np.nan,
        summary["profit"] / summary["sales"],
    )
    return summary.sort_values("profit", ascending=False)


def city_state_performance(lines: pd.DataFrame) -> pd.DataFrame:
    """Return sales and profit by city and state.

    The same city name in two states stays two rows. Sales and profit are
    summed from order lines.
    """
    summary = lines.groupby(["City", "State"], as_index=False).agg(
        sales=("Sales", "sum"),
        profit=("Profit", "sum"),
        lines=("Row ID", "size"),
        orders=("Order ID", "nunique"),
        customers=("Customer ID", "nunique"),
    )
    summary["margin"] = summary["profit"] / summary["sales"]
    return summary.sort_values("sales", ascending=False)


def grouped_performance(lines: pd.DataFrame, column: str) -> pd.DataFrame:
    """Return line sales and profit, plus distinct orders and customers, for one column."""
    summary = lines.groupby(column, as_index=False).agg(
        sales=("Sales", "sum"),
        profit=("Profit", "sum"),
        lines=("Row ID", "size"),
        orders=("Order ID", "nunique"),
        customers=("Customer ID", "nunique"),
    )
    summary["margin"] = summary["profit"] / summary["sales"]
    return summary.sort_values("sales", ascending=False)


def discount_performance(lines: pd.DataFrame) -> pd.DataFrame:
    """Return sales, profit, margin, and loss mix by discount band.

    The grain is the order line because discount can differ between lines in
    the same order.
    """
    work = lines.copy()
    work["loss_line"] = work["Profit"].lt(0)
    work["loss_sales"] = np.where(work["loss_line"], work["Sales"], 0)
    summary = work.groupby("discount_band", as_index=False).agg(
        sales=("Sales", "sum"),
        profit=("Profit", "sum"),
        lines=("Row ID", "size"),
        loss_lines=("loss_line", "sum"),
        loss_sales=("loss_sales", "sum"),
        orders=("Order ID", "nunique"),
    )
    summary["margin"] = summary["profit"] / summary["sales"]
    summary["loss_line_share"] = summary["loss_lines"] / summary["lines"]
    summary["loss_sales_share"] = summary["loss_sales"] / summary["sales"]
    return _in_band_order(summary, "discount_band")


def correlation_matrix(lines: pd.DataFrame) -> pd.DataFrame:
    """Return Pearson correlations among line-level numeric measures.

    Margin is recalculated from profit and sales. The coefficients do not
    identify what caused a change in profit.
    """
    work = lines.loc[:, ["Discount", "Sales", "Profit", "Quantity", "shipping_days"]].copy()
    work["line_margin"] = np.where(
        work["Sales"].eq(0),
        np.nan,
        work["Profit"] / work["Sales"],
    )
    values = work.loc[:, CORRELATION_COLUMNS].to_numpy(dtype=float)
    matrix = np.corrcoef(values, rowvar=False)
    return pd.DataFrame(matrix, index=list(CORRELATION_COLUMNS), columns=list(CORRELATION_COLUMNS))


def run_eda() -> int:
    """Read the Stage 2 outputs, write the EDA report and figures, and leave inputs unchanged."""
    try:
        settings = Settings.from_env()
        settings.validate()
        configure_logging(settings.log_level)
        cleaned_path = settings.processed_data_dir / CLEANED_FILENAME
        features_path = settings.features_dir / FEATURES_FILENAME
        before = {
            cleaned_path: _fingerprint(cleaned_path),
            features_path: _fingerprint(features_path),
            settings.raw_data_dir / "superstore.csv": _fingerprint(
                settings.raw_data_dir / "superstore.csv"
            ),
        }
        cleaned, features = load_analysis_tables(
            settings.processed_data_dir,
            settings.features_dir,
        )
        validate_tables(cleaned, features)
        lines = features.copy()
        lines["discount_band"] = lines["_discount_text"].map(assign_discount_band)
        lines = lines.drop(columns=["_discount_text"])
        orders = build_orders(lines)
        reference = rfm_reference_date(orders["order_date"])
        customers = build_customers(orders, reference)
        yearly = yearly_performance(lines)
        monthly = monthly_performance(lines)
        products = product_performance(lines)
        categories = grouped_performance(lines, "Category")
        subcategories = grouped_performance(lines, "Sub-Category")
        segments = grouped_performance(lines, "Segment")
        regions = grouped_performance(lines, "Region")
        states = grouped_performance(lines, "State")
        cities = city_state_performance(lines)
        discounts = discount_performance(lines)
        correlations = correlation_matrix(lines)
        ship_modes = _shipping_modes(orders)
        report = render_report(
            lines=lines,
            orders=orders,
            customers=customers,
            reference_date=reference,
            yearly=yearly,
            monthly=monthly,
            products=products,
            categories=categories,
            subcategories=subcategories,
            segments=segments,
            regions=regions,
            states=states,
            cities=cities,
            discounts=discounts,
            correlations=correlations,
            ship_modes=ship_modes,
        )
        figure_dir = settings.reports_dir / "figures"
        figures = build_figures(
            figure_dir,
            yearly=yearly,
            monthly=monthly,
            categories=categories,
            subcategories=subcategories,
            products=products,
            segments=segments,
            customers=customers,
            regions=regions,
            states=states,
            discounts=discounts,
            correlations=correlations,
            orders=orders,
            ship_modes=ship_modes,
            lines=lines,
        )
        report_path = settings.reports_dir / REPORT_NAME
        report_path.write_text(
            report.replace("{{figures}}", _figure_index(figures)),
            encoding="utf-8",
        )
        for path, fingerprint in before.items():
            if _fingerprint(path) != fingerprint:
                raise RuntimeError(f"Input file changed during EDA: {path}")
    except (OSError, ValueError, RuntimeError) as exc:
        LOGGER.error("%s", exc)
        print(f"EDA failed: {exc}", file=sys.stderr)
        return 1
    print(f"Report: {report_path}")
    print(f"Figures: {figure_dir}")
    print(f"Orders: {len(orders):,}")
    print(f"Customers: {len(customers):,}")
    print(f"Aggregate margin: {aggregate_margin(lines['Profit'], lines['Sales']):.2%}")
    return 0


def render_report(
    *,
    lines: pd.DataFrame,
    orders: pd.DataFrame,
    customers: pd.DataFrame,
    reference_date: pd.Timestamp,
    yearly: pd.DataFrame,
    monthly: pd.DataFrame,
    products: pd.DataFrame,
    categories: pd.DataFrame,
    subcategories: pd.DataFrame,
    segments: pd.DataFrame,
    regions: pd.DataFrame,
    states: pd.DataFrame,
    cities: pd.DataFrame,
    discounts: pd.DataFrame,
    correlations: pd.DataFrame,
    ship_modes: pd.DataFrame,
) -> str:
    """Render the EDA report. The ``{{figures}}`` token is replaced after charts are saved."""
    total_sales = float(lines["Sales"].sum())
    total_profit = float(lines["Profit"].sum())
    margin = aggregate_margin(lines["Profit"], lines["Sales"])
    inconsistent = int(
        (
            (orders["order_dates"] > 1)
            | (orders["customers"] > 1)
            | (orders["segments"] > 1)
            | (orders["regions"] > 1)
            | (orders["ship_modes"] > 1)
            | (orders["ship_day_values"] > 1)
        ).sum()
    )
    repeat_rate = float(customers["repeat_customer"].mean())
    losses = products.loc[products["profit"] < 0]
    loss_lines = int(lines["Profit"].lt(0).sum())
    sections = [
        _methodology(lines, orders, customers, reference_date, inconsistent),
        _sales_section(total_sales, total_profit, margin, yearly, monthly),
        _product_section(categories, subcategories, products, losses),
        _customer_section(customers, orders, segments, repeat_rate, total_sales),
        _region_section(regions, states, cities),
        _discount_section(discounts, correlations, loss_lines, len(lines)),
        _shipping_section(orders, ship_modes),
        "## Figures\n\n{{figures}}\n",
    ]
    return "\n".join(sections)


def build_figures(directory: Path, **frames: pd.DataFrame) -> list[Path]:
    """Create the Plotly figures and return the files that were written."""
    directory.mkdir(parents=True, exist_ok=True)
    png_ready = _png_supported()
    charts: list[tuple[str, Figure]] = [
        ("yearly_sales_profit", _yearly_chart(frames["yearly"])),
        ("monthly_trend", _monthly_chart(frames["monthly"])),
        ("seasonality_heatmap", _seasonality_chart(frames["monthly"])),
        ("category_performance", _grouped_bar(frames["categories"], "Category", "Category sales and profit")),
        ("subcategory_profit", _horizontal_bar(frames["subcategories"], "Sub-Category", "profit", "Sub-category profit")),
        ("top_bottom_products", _product_chart(frames["products"])),
        ("segment_performance", _grouped_bar(frames["segments"], "Segment", "Segment sales and profit")),
        ("top_customers", _customer_chart(frames["customers"])),
        ("rfm_scatter", _rfm_chart(frames["customers"])),
        ("region_performance", _grouped_bar(frames["regions"], "Region", "Region sales and profit")),
        ("state_profit", _state_chart(frames["states"])),
        ("discount_bands", _grouped_bar(frames["discounts"], "discount_band", "Sales and profit by discount band")),
        ("discount_profit_scatter", _discount_scatter(frames["lines"])),
        ("profit_by_discount_box", _discount_box(frames["lines"])),
        ("correlation_heatmap", _correlation_chart(frames["correlations"])),
        ("shipping_duration", _shipping_histogram(frames["orders"])),
        ("ship_mode", _ship_mode_chart(frames["ship_modes"])),
        ("shipping_by_region", _shipping_region_chart(frames["orders"])),
    ]
    written: list[Path] = []
    for stem, figure in charts:
        written.extend(_save_figure(figure, directory, stem, png_ready))
    if not png_ready:
        LOGGER.warning("Static PNG export is unavailable because Kaleido is not installed.")
    return written


def main() -> int:
    """Run the EDA pipeline."""
    return run_eda()


def _read_table(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Analysis file not found: {path}")
    frame = pd.read_csv(path, dtype=str, encoding="utf-8")
    if "Discount" in frame.columns:
        frame["_discount_text"] = frame["Discount"]
    for column in MONEY_COLUMNS:
        if column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    for column in ("order_year", "order_month", "order_quarter", "shipping_days"):
        if column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce").astype("Int64")
    for column in ("profit_margin", "sales_per_unit"):
        if column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    for column in DATE_COLUMNS:
        if column in frame.columns:
            frame[column] = pd.to_datetime(frame[column], format="%Y-%m-%d", errors="coerce")
    return frame


def _shipping_modes(orders: pd.DataFrame) -> pd.DataFrame:
    summary = orders.groupby("ship_mode", as_index=False).agg(
        orders=("Order ID", "nunique"),
        sales=("sales", "sum"),
        profit=("profit", "sum"),
        median_shipping_days=("shipping_days", "median"),
    )
    summary["margin"] = summary["profit"] / summary["sales"]
    return summary.sort_values("orders", ascending=False)


def _methodology(
    lines: pd.DataFrame,
    orders: pd.DataFrame,
    customers: pd.DataFrame,
    reference_date: pd.Timestamp,
    inconsistent_orders: int,
) -> str:
    return "\n".join(
        [
            "# Superstore exploratory analysis",
            "",
            f"- Order lines: {len(lines):,}",
            f"- Orders: {len(orders):,}",
            f"- Customers: {len(customers):,}",
            f"- Order dates: {lines['Order Date'].min():%Y-%m-%d} through {lines['Order Date'].max():%Y-%m-%d}",
            f"- RFM reference date: {reference_date:%Y-%m-%d}",
            "",
            "Sales and profit are summed from order lines. An order that contains several lines is one order, and a customer who places several orders is one customer. Average order value = Total sales / Distinct orders. Profit margin = Recorded profit divided by sales on the same lines. Lines with no recorded profit stay out of both figures and are not treated as zero profit. A recorded profit of zero remains in the margin. Average discount = Unweighted arithmetic mean of line-level discount rates, including zero-discount lines. Displayed dollar amounts round the summed total once to the nearest cent, and half a cent rounds up.",
            "",
            "The RFM reference date is the day after the latest order date. Recency is the number of days from that as-of date to the customer's last order. Frequency is the number of distinct orders. Monetary value is total sales. Scores are quintiles from 1 to 5, and 5 is the favorable end: more recent, more frequent, or higher sales. This is a preliminary scoring view, not a finished segmentation.",
            "",
            f"Orders whose date, customer, segment, region, ship mode, or shipping duration is not constant across lines: {inconsistent_orders:,}.",
            "",
            "Correlation coefficients describe how measures vary together. They do not show that one measure caused another.",
            "",
        ]
    )


def _sales_section(
    total_sales: float,
    total_profit: float,
    margin: float,
    yearly: pd.DataFrame,
    monthly: pd.DataFrame,
) -> str:
    seasonality = (
        monthly.groupby("order_month_name", as_index=False)["sales"].mean()
    )
    seasonality["order_month_name"] = pd.Categorical(
        seasonality["order_month_name"],
        categories=MONTH_ORDER,
        ordered=True,
    )
    seasonality = seasonality.sort_values("order_month_name")
    peak = seasonality.loc[seasonality["sales"].idxmax()]
    trough = seasonality.loc[seasonality["sales"].idxmin()]
    return "\n".join(
        [
            "## Sales and profitability",
            "",
            f"Total sales are {_money(total_sales)} and total profit is {_money(total_profit)}. Aggregate profit margin is {_pct(margin)}.",
            "",
            _table(
                yearly,
                {
                    "order_year": lambda value: f"{int(value)}",
                    "sales": _money,
                    "profit": _money,
                    "orders": lambda value: f"{int(value):,}",
                    "customers": lambda value: f"{int(value):,}",
                    "margin": _pct,
                    "Calendar year": str,
                    "sales_yoy": _optional_pct,
                    "profit_yoy": _optional_pct,
                },
                [
                    "order_year",
                    "sales",
                    "profit",
                    "margin",
                    "orders",
                    "customers",
                    "Calendar year",
                    "sales_yoy",
                    "profit_yoy",
                ],
            ),
            "",
            "A calendar year is complete only when observed order dates cover 1 January through 31 December. Orders in all 12 months do not make a year complete. In this file, 2014 and 2017 are partial calendar years and 2015 and 2016 are complete calendar years. Year-over-year rates still compare each year with the prior year's recorded sales and profit.",
            "",
            f"Average monthly sales peak in {peak['order_month_name']} ({_money(float(peak['sales']))}) and are lowest in {trough['order_month_name']} ({_money(float(trough['sales']))}). The monthly chart and seasonality heatmap show the year-by-year pattern.",
            "",
            "Figures: `figures/yearly_sales_profit.html`, `figures/monthly_trend.html`, `figures/seasonality_heatmap.html`.",
            "",
        ]
    )


def _product_section(
    categories: pd.DataFrame,
    subcategories: pd.DataFrame,
    products: pd.DataFrame,
    losses: pd.DataFrame,
) -> str:
    return "\n".join(
        [
            "## Products",
            "",
            "Category and product results sum order lines. Product grain is the cleaned product name. Conflicting Product IDs were not resolved, so a name is not treated as a unique catalog identifier. An order that buys from more than one category is included in each category's order count, so those order counts add up to more than the 5,009 orders.",
            "",
            _table(
                categories,
                _performance_formats("Category"),
                ["Category", "sales", "profit", "margin", "orders", "lines"],
            ),
            "",
            _table(
                subcategories,
                _performance_formats("Sub-Category"),
                ["Sub-Category", "sales", "profit", "margin", "orders"],
            ),
            "",
            f"Loss-making product names, those whose total profit is below zero: {len(losses):,}. The bottom 10 table shows the largest losses by total profit.",
            "",
            "### Top 10 products by profit",
            "",
            _table(products.head(10), _product_formats(), ["Product Name", "sales", "profit", "margin", "orders"]),
            "",
            "### Bottom 10 products by profit",
            "",
            _table(
                products.sort_values("profit").head(10),
                _product_formats(),
                ["Product Name", "sales", "profit", "margin", "orders"],
            ),
            "",
            "Figures: `figures/category_performance.html`, `figures/subcategory_profit.html`, `figures/top_bottom_products.html`.",
            "",
        ]
    )


def _customer_section(
    customers: pd.DataFrame,
    orders: pd.DataFrame,
    segments: pd.DataFrame,
    repeat_rate: float,
    total_sales: float,
) -> str:
    overall_aov = float(orders["sales"].sum()) / len(orders)
    multi_segment = int(customers["segment_count"].gt(1).sum())
    top = customers.sort_values("sales", ascending=False).head(20)
    frequency = customers["orders"].value_counts().sort_index().head(8)
    return "\n".join(
        [
            "## Customers",
            "",
            f"Unique customers: {len(customers):,}. Distinct orders: {len(orders):,}. Overall average order value is {_money(overall_aov)}. Repeat customers, those with more than one order, are {_pct(repeat_rate)} of customers.",
            "",
            "Segment sales are line sums, so revenue is not double-counted. A customer who appears in more than one segment is included in each segment's customer count.",
            "",
            f"Customers observed in more than one segment: {multi_segment:,}.",
            "",
            _table(
                segments,
                _performance_formats("Segment"),
                ["Segment", "sales", "profit", "margin", "orders", "customers"],
            ),
            "",
            "### Order frequency",
            "",
            _pairs_table("Orders per customer", "Customers", frequency),
            "",
            "### Top 20 customers by sales",
            "",
            _table(
                top,
                {
                    "customer_id": str,
                    "customer_name": _md,
                    "orders": lambda value: f"{int(value):,}",
                    "sales": _money,
                    "profit": _money,
                    "average_order_value": _money,
                    "recency_days": lambda value: f"{int(value):,}",
                },
                [
                    "customer_id",
                    "customer_name",
                    "orders",
                    "sales",
                    "profit",
                    "average_order_value",
                    "recency_days",
                ],
            ),
            "",
            "### Preliminary RFM",
            "",
            _table(
                customers.groupby(["r_score", "f_score", "m_score"], as_index=False).size().sort_values("size", ascending=False).head(10),
                {
                    "r_score": lambda value: f"{int(value)}",
                    "f_score": lambda value: f"{int(value)}",
                    "m_score": lambda value: f"{int(value)}",
                    "size": lambda value: f"{int(value):,}",
                },
                ["r_score", "f_score", "m_score", "size"],
            ),
            "",
            f"Median recency is {customers['recency_days'].median():.0f} days, median frequency is {customers['frequency'].median():.0f} orders, and median monetary value is {_money(float(customers['monetary'].median()))}. Top-customer sales are {_pct(float(top['sales'].sum()) / total_sales)} of total sales.",
            "",
            "Figures: `figures/segment_performance.html`, `figures/top_customers.html`, `figures/rfm_scatter.html`.",
            "",
        ]
    )


def _region_section(
    regions: pd.DataFrame,
    states: pd.DataFrame,
    cities: pd.DataFrame,
) -> str:
    return "\n".join(
        [
            "## Regions",
            "",
            "Regional sales and profit sum order lines. Each order belongs to one region, so regional order counts add up to the order total. A customer who buys in more than one region is counted in each region's customer total. Cities are grouped by city and state, so the same city name in two states is not one place.",
            "",
            _table(
                regions,
                _performance_formats("Region"),
                ["Region", "sales", "profit", "margin", "orders", "customers"],
            ),
            "",
            "### Top 10 states by profit",
            "",
            _table(
                states.sort_values("profit", ascending=False).head(10),
                _performance_formats("State"),
                ["State", "sales", "profit", "margin", "orders"],
            ),
            "",
            "### Bottom 10 states by profit",
            "",
            _table(
                states.sort_values("profit").head(10),
                _performance_formats("State"),
                ["State", "sales", "profit", "margin", "orders"],
            ),
            "",
            "### Top 10 cities by sales",
            "",
            "Each row is one city in one state.",
            "",
            _table(
                cities.head(10),
                {**_performance_formats("City"), "State": _md},
                ["City", "State", "sales", "profit", "margin", "orders"],
            ),
            "",
            "### Bottom 10 cities by profit",
            "",
            "Loss-making city ranks use the same city and state grouping.",
            "",
            _table(
                cities.sort_values("profit").head(10),
                {**_performance_formats("City"), "State": _md},
                ["City", "State", "sales", "profit", "margin", "orders"],
            ),
            "",
            "Figures: `figures/region_performance.html`, `figures/state_profit.html`.",
            "",
        ]
    )


def _discount_section(
    discounts: pd.DataFrame,
    correlations: pd.DataFrame,
    loss_lines: int,
    line_count: int,
) -> str:
    discount_profit = float(correlations.loc["Discount", "Profit"])
    discount_margin = float(correlations.loc["Discount", "line_margin"])
    return "\n".join(
        [
            "## Discounts",
            "",
            "Discount bands are line-level because a line's discount can differ from the rest of its order. The bands are No Discount (exactly 0%), Low (greater than 0% and up to 20%), Moderate (greater than 20% and up to 40%), High (greater than 40% and up to 60%), and Very High (greater than 60% and up to 100%). Margin in the table is total profit divided by total sales inside the band. The table describes the recorded lines. It does not show that a discount caused the profit.",
            "",
            f"Negative-profit lines: {loss_lines:,} of {line_count:,} ({loss_lines / line_count:.1%}).",
            "",
            _table(
                discounts,
                {
                    "discount_band": str,
                    "sales": _money,
                    "profit": _money,
                    "margin": _pct,
                    "lines": lambda value: f"{int(value):,}",
                    "loss_lines": lambda value: f"{int(value):,}",
                    "loss_line_share": _pct,
                    "loss_sales_share": _pct,
                },
                [
                    "discount_band",
                    "sales",
                    "profit",
                    "margin",
                    "lines",
                    "loss_lines",
                    "loss_line_share",
                    "loss_sales_share",
                ],
            ),
            "",
            f"Pearson correlation of discount and profit is {discount_profit:.3f}. Pearson correlation of discount and line margin is {discount_margin:.3f}. These associations do not establish that changing a discount would cause the observed profit difference.",
            "",
            _table(
                correlations.reset_index().rename(columns={"index": "measure"}),
                {column: (str if column == "measure" else _number) for column in ["measure", *correlations.columns]},
                ["measure", *list(correlations.columns)],
            ),
            "",
            "Figures: `figures/discount_bands.html`, `figures/discount_profit_scatter.html`, `figures/profit_by_discount_box.html`, `figures/correlation_heatmap.html`.",
            "",
        ]
    )


def _shipping_section(orders: pd.DataFrame, ship_modes: pd.DataFrame) -> str:
    duration = orders["shipping_days"]
    return "\n".join(
        [
            "## Shipping",
            "",
            "Shipping duration and ship mode counts are summarised at order level. A multi-line order contributes once to the duration distribution. Sales and profit in the ship-mode table are the sum of order-line amounts, rounded once to the nearest cent. Half a cent rounds up. Lines are not rounded before they are added.",
            "",
            f"Order shipping duration ranges from {duration.min():.0f} to {duration.max():.0f} days. The median is {duration.median():.1f} days and the mean is {duration.mean():.2f} days.",
            "",
            _table(
                ship_modes,
                {
                    "ship_mode": str,
                    "orders": lambda value: f"{int(value):,}",
                    "sales": _money,
                    "profit": _money,
                    "margin": _pct,
                    "median_shipping_days": lambda value: f"{float(value):.1f}",
                },
                ["ship_mode", "orders", "sales", "profit", "margin", "median_shipping_days"],
            ),
            "",
            "Figures: `figures/shipping_duration.html`, `figures/ship_mode.html`, `figures/shipping_by_region.html`.",
            "",
        ]
    )


def _yearly_chart(yearly: pd.DataFrame) -> Figure:
    melted = yearly.melt(
        id_vars=["order_year"],
        value_vars=["sales", "profit"],
        var_name="measure",
        value_name="amount",
    )
    figure = px.bar(
        melted,
        x="order_year",
        y="amount",
        color="measure",
        barmode="group",
        title="Sales and profit by year",
        labels={"order_year": "Year", "amount": "Amount", "measure": "Measure"},
    )
    return _style(figure)


def _monthly_chart(monthly: pd.DataFrame) -> Figure:
    chart = monthly.copy()
    chart["month"] = pd.to_datetime(
        dict(year=chart["order_year"], month=chart["order_month"], day=1)
    )
    figure = px.line(
        chart,
        x="month",
        y=["sales", "profit"],
        title="Monthly sales and profit",
        labels={"month": "Month", "value": "Amount", "variable": "Measure"},
    )
    return _style(figure)


def _seasonality_chart(monthly: pd.DataFrame) -> Figure:
    pivot = monthly.pivot(index="order_month_name", columns="order_year", values="sales")
    pivot = pivot.reindex(MONTH_ORDER)
    figure = px.imshow(
        pivot,
        title="Sales by month and year",
        labels={"x": "Year", "y": "Month", "color": "Sales"},
        aspect="auto",
        text_auto=",.0f",
    )
    return _style(figure)


def _grouped_bar(frame: pd.DataFrame, name: str, title: str) -> Figure:
    melted = frame.melt(
        id_vars=[name],
        value_vars=["sales", "profit"],
        var_name="measure",
        value_name="amount",
    )
    figure = px.bar(
        melted,
        x=name,
        y="amount",
        color="measure",
        barmode="group",
        title=title,
        labels={name: name, "amount": "Amount", "measure": "Measure"},
    )
    return _style(figure)


def _horizontal_bar(frame: pd.DataFrame, name: str, value: str, title: str) -> Figure:
    ordered = frame.sort_values(value)
    figure = px.bar(
        ordered,
        x=value,
        y=name,
        orientation="h",
        title=title,
        labels={value: value.replace("_", " ").title(), name: name},
    )
    return _style(figure)


def _product_chart(products: pd.DataFrame) -> Figure:
    selected = pd.concat(
        [
            products.head(10).assign(group="Top 10 profit"),
            products.sort_values("profit").head(10).assign(group="Bottom 10 profit"),
        ]
    )
    figure = px.bar(
        selected.sort_values("profit"),
        x="profit",
        y="Product Name",
        color="group",
        orientation="h",
        title="Top and bottom 10 products by profit",
        labels={"profit": "Profit"},
    )
    figure.update_layout(height=700)
    return _style(figure)


def _customer_chart(customers: pd.DataFrame) -> Figure:
    top = customers.sort_values("sales", ascending=False).head(20)
    figure = px.bar(
        top.sort_values("sales"),
        x="sales",
        y="customer_name",
        orientation="h",
        title="Top 20 customers by sales",
        labels={"sales": "Sales", "customer_name": "Customer"},
    )
    figure.update_layout(height=650)
    return _style(figure)


def _rfm_chart(customers: pd.DataFrame) -> Figure:
    figure = px.scatter(
        customers,
        x="recency_days",
        y="monetary",
        size="frequency",
        color="rfm_score",
        title="Preliminary RFM: recency, monetary value, and order frequency",
        labels={
            "recency_days": "Recency (days)",
            "monetary": "Monetary value (sales)",
            "frequency": "Orders",
            "rfm_score": "RFM score",
        },
        hover_data=["customer_id", "customer_name", "r_score", "f_score", "m_score"],
    )
    return _style(figure)


def _state_chart(states: pd.DataFrame) -> Figure:
    selected = pd.concat(
        [
            states.sort_values("profit", ascending=False).head(10),
            states.sort_values("profit").head(10),
        ]
    )
    figure = px.bar(
        selected.sort_values("profit"),
        x="profit",
        y="State",
        orientation="h",
        title="Top and bottom 10 states by profit",
        labels={"profit": "Profit"},
    )
    return _style(figure)


def _discount_scatter(lines: pd.DataFrame) -> Figure:
    figure = px.scatter(
        lines,
        x="Discount",
        y="Profit",
        color="discount_band",
        category_orders={"discount_band": list(BAND_ORDER)},
        opacity=0.35,
        title="Line profit and discount",
        labels={"Discount": "Discount", "Profit": "Profit", "discount_band": "Discount band"},
    )
    return _style(figure)


def _discount_box(lines: pd.DataFrame) -> Figure:
    figure = px.box(
        lines,
        x="discount_band",
        y="Profit",
        category_orders={"discount_band": list(BAND_ORDER)},
        title="Profit distribution by discount band",
        labels={"discount_band": "Discount band", "Profit": "Profit"},
    )
    return _style(figure)


def _correlation_chart(correlations: pd.DataFrame) -> Figure:
    figure = px.imshow(
        correlations,
        zmin=-1,
        zmax=1,
        color_continuous_scale="RdBu",
        title="Line-level Pearson correlations",
        text_auto=".2f",
        aspect="auto",
    )
    return _style(figure)


def _shipping_histogram(orders: pd.DataFrame) -> Figure:
    figure = px.histogram(
        orders,
        x="shipping_days",
        nbins=8,
        title="Order shipping duration",
        labels={"shipping_days": "Shipping days", "count": "Orders"},
    )
    return _style(figure)


def _ship_mode_chart(ship_modes: pd.DataFrame) -> Figure:
    figure = px.bar(
        ship_modes,
        x="ship_mode",
        y=["sales", "profit"],
        barmode="group",
        title="Sales and profit by ship mode",
        labels={"ship_mode": "Ship mode", "value": "Amount", "variable": "Measure"},
    )
    return _style(figure)


def _shipping_region_chart(orders: pd.DataFrame) -> Figure:
    summary = orders.groupby(["region", "ship_mode"], as_index=False)["shipping_days"].median()
    figure = px.bar(
        summary,
        x="region",
        y="shipping_days",
        color="ship_mode",
        barmode="group",
        title="Median order shipping days by region and ship mode",
        labels={
            "region": "Region",
            "shipping_days": "Median shipping days",
            "ship_mode": "Ship mode",
        },
    )
    return _style(figure)


def _style(figure: Figure) -> Figure:
    figure.update_layout(template="plotly_white", margin={"l": 40, "r": 20, "t": 60, "b": 40})
    return figure


def _save_figure(figure: Figure, directory: Path, stem: str, png_ready: bool) -> list[Path]:
    html_path = directory / f"{stem}.html"
    figure.write_html(html_path, include_plotlyjs="cdn", full_html=True)
    written = [html_path]
    if not png_ready:
        return written
    png_path = directory / f"{stem}.png"
    try:
        figure.write_image(png_path, width=1100, height=650, scale=2)
    except (OSError, ValueError, RuntimeError) as exc:
        LOGGER.warning("Could not write %s: %s", png_path.name, exc)
        return written
    written.append(png_path)
    return written


def _png_supported() -> bool:
    try:
        import kaleido  # noqa: F401
    except ImportError:
        return False
    return True


def _figure_index(paths: list[Path]) -> str:
    lines = ["| Figure | HTML | PNG |", "| --- | --- | --- |"]
    html_paths = [path for path in paths if path.suffix == ".html"]
    png_names = {path.stem for path in paths if path.suffix == ".png"}
    for path in html_paths:
        png = f"[PNG](figures/{path.stem}.png)" if path.stem in png_names else "Not exported"
        lines.append(f"| {path.stem} | [HTML](figures/{path.name}) | {png} |")
    if not png_names:
        lines.extend(
            [
                "",
                "Static PNG files were not written. Plotly's static image export requires Kaleido, which is not installed in this environment. The HTML charts are interactive.",
            ]
        )
    return "\n".join(lines)


def _in_band_order(frame: pd.DataFrame, column: str) -> pd.DataFrame:
    ordered = frame.copy()
    ordered[column] = pd.Categorical(ordered[column], categories=BAND_ORDER, ordered=True)
    return ordered.sort_values(column)


def _performance_formats(name: str) -> dict[str, object]:
    return {
        name: _md,
        "sales": _money,
        "profit": _money,
        "margin": _pct,
        "orders": lambda value: f"{int(value):,}",
        "customers": lambda value: f"{int(value):,}",
        "lines": lambda value: f"{int(value):,}",
    }


def _product_formats() -> dict[str, object]:
    return {
        "Product Name": _md,
        "sales": _money,
        "profit": _money,
        "margin": _optional_pct,
        "orders": lambda value: f"{int(value):,}",
    }


def _table(frame: pd.DataFrame, formats: dict[str, object], columns: list[str]) -> str:
    headers = columns
    rows: list[tuple[str, ...]] = []
    for record in frame.loc[:, columns].itertuples(index=False, name=None):
        formatted = []
        for column, value in zip(columns, record, strict=True):
            formatter = formats[column]
            formatted.append(str(formatter(value)))
        rows.append(tuple(formatted))
    return _markdown(headers, rows)


def _pairs_table(label: str, count_label: str, series: pd.Series) -> str:
    rows = [(str(index), f"{int(value):,}") for index, value in series.items()]
    return _markdown([label, count_label], rows)


def _markdown(headers: list[str], rows: list[tuple[str, ...]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def _money(value: object) -> str:
    return format_currency(value)


def _pct(value: object) -> str:
    return f"{float(value):.1%}"


def _optional_pct(value: object) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)) or pd.isna(value):
        return ""
    return _pct(value)


def _number(value: object) -> str:
    return f"{float(value):.3f}"


def _md(value: object) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def _fingerprint(path: Path) -> str:
    if not path.is_file():
        raise FileNotFoundError(f"Required file not found: {path}")
    return hashlib.sha256(path.read_bytes()).hexdigest()


if __name__ == "__main__":
    sys.exit(main())
