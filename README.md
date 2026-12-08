# Superstore Analytics

A portfolio dashboard for descriptive analysis of one retail dataset. It loads a local cleaned Sample Superstore table and presents seven sections in Streamlit with Plotly charts. There is no login and no file upload in the public application.

This repository is a portfolio project. It is not a production service. The dashboard is not publicly deployed.

## Dashboard

The public sidebar has seven sections:

1. Overview
2. Sales
3. Products
4. Customers
5. Regions
6. Discounts
7. Shipping

Each section summarises the loaded table for the shared order-date range and draws Plotly charts. It does not train models and it does not accept uploads.

## Technology

The public dashboard uses:

- Python 3.14.1 (the project requires Python 3.14 or newer)
- Streamlit 1.68.0
- pandas 2.3.3
- NumPy 2.5.5
- Plotly 7.2.0

Those four packages are pinned in `requirements-dashboard.txt`. `requirements.txt` and `pyproject.toml` still list the larger set used by retained cleaning, upload, predictive, and identity modules. Those extra packages are not imported by `dashboard/app.py`.

## Install

From the project root, with Python 3.14:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dashboard.txt
```

That install is enough to start the public dashboard. The application adds the repository root to its import path, so an editable install is not required for `dashboard/app.py`.

To run the full test suite and the retained modules, install the broader set instead:

```powershell
python -m pip install -e ".[dev]"
```

## Dataset

The dashboard expects the cleaned Sample Superstore table: 9,994 order lines, with order dates from 3 January 2014 through 30 December 2017. This repository does not contain the dataset. Redistribution rights for the Sample Superstore file have not been established, so the CSV files stay out of Git and must not be published or uploaded to a host.

Obtain a copy yourself. Place the original file at `data/raw/superstore.csv` and the cleaned table at `data/processed/superstore_cleaned.csv`. The public application reads only the cleaned file. It does not download the dataset, embed it, or overwrite it.

Both CSV patterns are listed in `.gitignore`. A missing, empty, or invalid cleaned file stops the page with a short message and does not invent a table. Order date and sales are required.

On a correct cleaned file the full date range shows:

- Sales: $2,297,200.86
- Profit: $286,397.02
- Profit margin: 12.5%
- Orders: 5,009
- Average order value: $458.61
- Average discount: 0.156203

## Run locally

From the project root, with `data/processed/superstore_cleaned.csv` present:

```powershell
streamlit run dashboard/app.py
```

Streamlit serves the app on your machine. This command does not deploy it.

## Project structure

```text
dashboard/app.py                 Public entry point
dashboard/canonical_loader.py    Cleaned CSV loader and validation
dashboard/pages/                 Seven public sections
dashboard/components/            Shared charts, filters, and insight text
dashboard/legacy_pages/          Retained upload, management, predictive, and settings pages
requirements-dashboard.txt       Pinned packages for the public dashboard
requirements.txt                 Full local dependency ranges, left unchanged
src/analytics/                   Descriptive measures
src/data/                        Schema, cleaning, and file loading
src/predictive/                  Retained forecasting code, not in the public sidebar
data/raw/                        Original file, not committed
data/processed/                  Cleaned table read by the dashboard, not committed
```

Streamlit 1.68 treats every Python file in `dashboard/pages/`, other than `__init__.py`, as a route. The upload, data-management, predictive, and settings modules live in `dashboard/legacy_pages/` so those routes are not registered. The public shell does not import them. Streamlit's own page list is hidden in `.streamlit/config.toml`.

## Tests

From the project root, after the full development install:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_public_dashboard.py tests/test_dashboard_architecture.py tests/test_executive_overview.py tests/test_sales_dashboard.py tests/test_product_dashboard.py tests/test_customer_dashboard.py tests/test_regional_dashboard.py tests/test_discount_dashboard.py tests/test_shipping_dashboard.py tests/test_dashboard_integration.py tests/test_shared_date_filter.py tests/test_analytics_foundation.py tests/test_sales_analytics.py tests/test_product_analytics.py tests/test_customer_analytics.py tests/test_regional_analytics.py tests/test_discount_analytics.py tests/test_shipping_analytics.py tests/test_schema.py tests/test_eda.py tests/test_clean_dataset.py tests/test_feature_engineering.py tests/test_file_loader.py tests/test_upload_workflow.py tests/test_upload_acceptance.py tests/test_config.py
```

Public tests cover the seven sections, dataset loading, filtering, and rendering. Upload tests exercise retained upload modules. They do not expect those modules in the public sidebar.

## Licensing limitation

Tableau publishes a fictitious “Superstore Sales” sample, and this project’s table matches that familiar 9,994-row extract. A licence that allows copying the file into a public repository or a public application was not established. Do not commit the CSV files, do not add a public download link for them, and do not upload them to a hosting provider. The in-app CSV buttons export figures from whatever table is loaded locally. They are not a licence to republish the source file.

## Portfolio scope

The application demonstrates exploratory business intelligence on one known dataset. It does not include a login, a hosted database, or a public deployment.
