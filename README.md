# Superstore Analytics

A public portfolio dashboard for descriptive and exploratory analysis of one retail dataset. It loads the cleaned Sample Superstore table and presents it in Streamlit with Plotly charts. There is no login and no file upload in the public application.

This repository is a public portfolio project. It is not a production SaaS product. The public dashboard has no login.

## Dataset

The dashboard is built for the Sample Superstore table: 9,994 order lines. This repository does not contain the dataset. Obtain the source yourself and prepare `data/processed/superstore_cleaned.csv` locally before starting the application. When you have the original file, place it at `data/raw/superstore.csv`. The dashboard reads only the cleaned file.

Preparation keeps the original Superstore column names in the cleaned file. At startup the application reads that file as text, maps columns to the canonical schema in `src/data/schema.py`, and validates the table before any chart is drawn. Order date and sales are required. A missing file, an empty file, or a failed validation stops the page with a short message and does not invent a dataset.

Both CSV files are listed in `.gitignore`. A local copy of the cleaned file is required to start the dashboard. The application does not download or overwrite either file.

## Dashboard

The public sidebar has seven sections:

1. Overview
2. Sales
3. Products
4. Customers
5. Regions
6. Discounts
7. Shipping

Each section is descriptive. It summarises the loaded table, applies the on-page filters, and draws Plotly charts. It does not train models and it does not accept uploads.

The interface uses Streamlit. Charts use Plotly. Tables use pandas.

## Install

Python 3.14 or newer. From the project root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

A `.venv` may already exist. Dependencies are declared in `pyproject.toml` and `requirements.txt`. The public dashboard uses Streamlit, pandas, NumPy, and Plotly. Other packages in those files support retained modules that are not launched by `dashboard/app.py`.

## Run

From the project root, with `data/processed/superstore_cleaned.csv` present:

```powershell
streamlit run dashboard/app.py
```

## Project structure

```text
dashboard/app.py              Public entry point
dashboard/canonical_loader.py Cleaned CSV loader and validation
dashboard/pages/              Seven public sections
dashboard/legacy_pages/       Retained upload, management, predictive, and settings pages
dashboard/page_support.py     Shared page helpers kept outside Streamlit page discovery
src/analytics/                Descriptive measures and exploratory analysis
src/data/                     Schema, cleaning, features, and file loading
src/predictive/               Retained forecasting code, not in the public sidebar
tests/                        Public, analytics, schema, and retained-module tests
data/raw/                     Original Sample Superstore file, not committed
data/processed/               Cleaned table read by the dashboard, not committed
```

Streamlit 1.68 treats every Python file in `dashboard/pages/`, other than `__init__.py`, as a route. The upload, data-management, predictive, and settings modules live in `dashboard/legacy_pages/` so those routes are not registered. The public shell does not import them. Streamlit's own page list is hidden in `.streamlit/config.toml`.

## Tests

From the project root:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_public_dashboard.py tests/test_dashboard_architecture.py tests/test_executive_overview.py tests/test_sales_dashboard.py tests/test_product_dashboard.py tests/test_customer_dashboard.py tests/test_regional_dashboard.py tests/test_discount_dashboard.py tests/test_shipping_dashboard.py tests/test_dashboard_integration.py tests/test_analytics_foundation.py tests/test_sales_analytics.py tests/test_product_analytics.py tests/test_customer_analytics.py tests/test_regional_analytics.py tests/test_discount_analytics.py tests/test_shipping_analytics.py tests/test_schema.py tests/test_eda.py tests/test_clean_dataset.py tests/test_feature_engineering.py tests/test_file_loader.py tests/test_upload_workflow.py tests/test_upload_acceptance.py tests/test_config.py
```

Public tests cover the seven sections, dataset loading, filtering, and rendering. Upload and validation tests exercise the retained upload modules. They do not expect upload, data management, predictive analytics, or settings in the public sidebar.

## Portfolio scope

The public application demonstrates exploratory business intelligence on one known dataset. It does not include a login, a hosted database, or the Sample Superstore files.
