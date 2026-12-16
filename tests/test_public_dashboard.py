"""Public Sample Superstore dashboard. No login and no upload."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from dashboard.canonical_loader import CanonicalDatasetError, default_cleaned_path, load_canonical_dataset
from dashboard.components.sidebar import PUBLIC_NAVIGATION
from dashboard.pages import PUBLIC_PAGES
from dashboard.state import ActiveDataset
from tests.optional_sample import optional_cleaned_sample

APP = Path(__file__).resolve().parents[1] / "dashboard" / "app.py"
PUBLIC_ENTRYPOINTS = (
    Path(__file__).resolve().parents[1] / "dashboard" / "app.py",
    Path(__file__).resolve().parents[1] / "dashboard" / "components" / "sidebar.py",
    Path(__file__).resolve().parents[1] / "dashboard" / "pages" / "__init__.py",
)


@optional_cleaned_sample
def test_canonical_csv_validates_and_builds_the_active_dataset() -> None:
    dataset = load_canonical_dataset(default_cleaned_path())
    assert isinstance(dataset, ActiveDataset)
    assert dataset.source_name == "superstore_cleaned.csv"
    assert dataset.row_count == 9994
    assert dataset.column_count == len(dataset.columns)
    assert dataset.columns[:2] == ("category", "city")
    assert "order_date" in dataset.columns
    assert "sales" in dataset.columns
    assert "Row ID" not in dataset.columns
    assert pd.api.types.is_datetime64_any_dtype(dataset.frame["order_date"])
    assert dataset.frame["sales"].notna().all()
    assert any(item.name == "sales" and item.available for item in dataset.capabilities)


def test_missing_csv_reports_a_user_facing_message(tmp_path: Path) -> None:
    missing = tmp_path / "missing.csv"
    with pytest.raises(CanonicalDatasetError, match="could not be found") as caught:
        load_canonical_dataset(missing)
    assert str(missing) not in caught.value.message
    assert "Sample Superstore" in caught.value.message


def test_empty_csv_reports_that_there_are_no_order_lines(tmp_path: Path) -> None:
    path = tmp_path / "empty.csv"
    path.write_text("Order Date,Sales\n", encoding="utf-8")
    with pytest.raises(CanonicalDatasetError, match="no order lines"):
        load_canonical_dataset(path)


def test_invalid_csv_reports_schema_failure(tmp_path: Path) -> None:
    path = tmp_path / "invalid.csv"
    path.write_text("Order Date,Sales\nnot-a-date,10\n", encoding="utf-8")
    with pytest.raises(CanonicalDatasetError, match="could not be validated"):
        load_canonical_dataset(path)


def test_public_navigation_is_the_seven_sections_without_authentication() -> None:
    assert tuple(PUBLIC_PAGES) == PUBLIC_NAVIGATION
    assert PUBLIC_NAVIGATION == (
        "Overview",
        "Sales",
        "Products",
        "Customers",
        "Regions",
        "Discounts",
        "Shipping",
    )
    for path in PUBLIC_ENTRYPOINTS:
        source = path.read_text(encoding="utf-8")
        assert "identity_enforced" not in source
        assert "identity_gate" not in source
    pages = PUBLIC_ENTRYPOINTS[2].read_text(encoding="utf-8")
    for retired in ("data_upload", "data_management", "predictive", "settings"):
        assert retired not in pages


@optional_cleaned_sample
def test_public_navigation_loads_sample_and_switches_sections() -> None:
    app = AppTest.from_file(str(APP), default_timeout=180)
    app.run()
    assert not app.exception
    navigation = _navigation(app)
    assert tuple(navigation.options) == PUBLIC_NAVIGATION
    assert not any("Sign in required" in str(item.value) for item in app.markdown)
    assert app.session_state["active_dataset"].row_count == 9994
    app.session_state["analytics_cache"]["marker"] = "kept"
    app.run()
    assert not app.exception
    assert app.session_state["analytics_cache"]["marker"] == "kept"
    assert app.session_state["active_dataset"].row_count == 9994
    for section in PUBLIC_NAVIGATION:
        _navigation(app).set_value(section).run()
        assert not app.exception, section


def test_streamlit_discovers_only_the_seven_public_pages() -> None:
    """Match Streamlit 1.68 ``_mpa_v1``: every pages/*.py except ``__init__.py`` is a route."""
    root = Path(__file__).resolve().parents[1]
    pages = root / "dashboard" / "pages"
    discovered = sorted(
        path.name
        for path in pages.glob("*.py")
        if path.name.endswith(".py") and not path.name.startswith(".") and path.name != "__init__.py"
    )
    assert discovered == [
        "customers.py",
        "discounts.py",
        "overview.py",
        "products.py",
        "regions.py",
        "sales.py",
        "shipping.py",
    ]
    legacy = root / "dashboard" / "legacy_pages"
    for name in ("data_upload.py", "data_management.py", "settings.py"):
        assert (legacy / name).is_file()
        assert not (pages / name).exists()
    assert (root / "dashboard" / "page_support.py").is_file()
    assert not (pages / "common.py").exists()


def _navigation(app: AppTest):
    return next(item for item in app.radio if "Overview" in list(item.options) and "Shipping" in list(item.options))
