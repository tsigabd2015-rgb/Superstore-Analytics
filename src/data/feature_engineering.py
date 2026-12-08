"""Derived Superstore features.

Features are calculated from cleaned values in memory. Sales, profit, quantity,
and discount are not changed. A zero denominator becomes a missing feature
instead of an infinite value.
"""

from __future__ import annotations

import sys
from decimal import Decimal, InvalidOperation

import pandas as pd

DATE_FORMAT = "%m/%d/%Y"
MONTH_NAMES = (
    "",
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
FEATURE_COLUMNS = (
    "order_year",
    "order_month",
    "order_quarter",
    "order_month_name",
    "shipping_days",
    "profit_margin",
    "discount_band",
    "sales_per_unit",
)

# Upper bounds are inclusive. A 20% discount is Low, not Medium.
DISCOUNT_BANDS = (
    ("No discount", Decimal("0"), Decimal("0")),
    ("Low (0-20%]", Decimal("0"), Decimal("0.20")),
    ("Medium (20-40%]", Decimal("0.20"), Decimal("0.40")),
    ("High (40-60%]", Decimal("0.40"), Decimal("0.60")),
    ("Deep (60-100%]", Decimal("0.60"), Decimal("1")),
)


def add_features(cleaned: pd.DataFrame) -> pd.DataFrame:
    """Add derived columns to a cleaned order-line table.

    Args:
        cleaned: Cleaned Superstore rows. Date columns may be datetimes or
            month/day/year text. Financial columns keep their source text.

    Returns:
        A copy of ``cleaned`` with the derived feature columns appended.

    Raises:
        ValueError: A date or financial value cannot be parsed.
    """
    features = cleaned.copy()
    order_dates = _as_dates(features["Order Date"])
    ship_dates = _as_dates(features["Ship Date"])
    features["order_year"] = order_dates.dt.year.astype(int)
    features["order_month"] = order_dates.dt.month.astype(int)
    features["order_quarter"] = order_dates.dt.quarter.astype(int)
    features["order_month_name"] = order_dates.dt.month.map(
        lambda month: MONTH_NAMES[int(month)]
    )
    features["shipping_days"] = (ship_dates - order_dates).dt.days.astype(int)
    margins: list[float | None] = []
    bands: list[str] = []
    unit_sales: list[float | None] = []
    for sales, profit, quantity, discount in zip(
        features["Sales"],
        features["Profit"],
        features["Quantity"],
        features["Discount"],
        strict=True,
    ):
        margins.append(calculate_profit_margin(str(profit), str(sales)))
        bands.append(assign_discount_band(str(discount)))
        unit_sales.append(calculate_sales_per_unit(str(sales), str(quantity)))
    features["profit_margin"] = margins
    features["discount_band"] = bands
    features["sales_per_unit"] = unit_sales
    return features


def assign_discount_band(discount: str) -> str:
    """Return the documented discount band for a source discount value.

    Args:
        discount: Discount text from the source file, such as ``0.2``.

    Returns:
        Band name. Values outside 0 through 1 return ``Outside 0-100%``.

    Raises:
        ValueError: ``discount`` is not a number.
    """
    try:
        value = Decimal(discount)
    except InvalidOperation as exc:
        raise ValueError(f"Discount is not numeric: {discount!r}") from exc
    if value == 0:
        return "No discount"
    if Decimal("0") < value <= Decimal("0.20"):
        return "Low (0-20%]"
    if Decimal("0.20") < value <= Decimal("0.40"):
        return "Medium (20-40%]"
    if Decimal("0.40") < value <= Decimal("0.60"):
        return "High (40-60%]"
    if Decimal("0.60") < value <= Decimal("1"):
        return "Deep (60-100%]"
    return "Outside 0-100%"


def calculate_profit_margin(profit: str, sales: str) -> float | None:
    """Return profit divided by sales.

    Args:
        profit: Source profit text.
        sales: Source sales text.

    Returns:
        The margin as a float, or ``None`` when sales are zero.
    """
    sales_value = Decimal(sales)
    if sales_value == 0:
        return None
    return float(Decimal(profit) / sales_value)


def calculate_sales_per_unit(sales: str, quantity: str) -> float | None:
    """Return sales divided by quantity.

    Args:
        sales: Source sales text.
        quantity: Source quantity text.

    Returns:
        Sales per unit as a float, or ``None`` when quantity is zero.
    """
    quantity_value = Decimal(quantity)
    if quantity_value == 0:
        return None
    return float(Decimal(sales) / quantity_value)


def _as_dates(values: pd.Series) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(values):
        return values
    parsed = pd.to_datetime(values, format=DATE_FORMAT, errors="coerce")
    if int(parsed.isna().sum()):
        raise ValueError("One or more dates do not match month/day/year.")
    return parsed


def main() -> int:
    """Run the Stage 2B cleaning and feature pipeline."""
    from src.data.clean_dataset import run_pipeline

    return run_pipeline()


if __name__ == "__main__":
    sys.exit(main())
