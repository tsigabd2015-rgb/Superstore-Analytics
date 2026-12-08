"""Public dashboard pages rendered by the workspace shell.

Streamlit 1.68 registers every ``*.py`` file in this folder, except
``__init__.py``, as a route beside ``app.py``. Only the seven public sections
belong here. Retained screens live in ``dashboard/legacy_pages``.
"""

from __future__ import annotations

from collections.abc import Callable

from dashboard.pages.customers import render as render_customers
from dashboard.pages.discounts import render as render_discounts
from dashboard.pages.overview import render as render_overview
from dashboard.pages.products import render as render_products
from dashboard.pages.regions import render as render_regions
from dashboard.pages.sales import render as render_sales
from dashboard.pages.shipping import render as render_shipping

PUBLIC_PAGES: dict[str, Callable[[], None]] = {
    "Overview": render_overview,
    "Sales": render_sales,
    "Products": render_products,
    "Customers": render_customers,
    "Regions": render_regions,
    "Discounts": render_discounts,
    "Shipping": render_shipping,
}


def render_section(section: str) -> None:
    """Render one public section."""
    renderer = PUBLIC_PAGES.get(section)
    if renderer is None:
        render_overview()
        return
    renderer()
