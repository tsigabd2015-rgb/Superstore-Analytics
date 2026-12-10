# Architecture

Superstore Analytics is a local Streamlit application. It shows descriptive, diagnostic, and explanatory figures for one retail order-line table. This document describes the code that the public dashboard uses. It does not describe a login, an API, or a deployed service. Those are not part of `dashboard/app.py`.

## Application structure

```text
dashboard/app.py                 Entry point. Sets the page and opens one section.
dashboard/canonical_loader.py    Reads and validates the cleaned CSV.
dashboard/layout.py              Theme and sidebar.
dashboard/state.py               Session dataset and cache keys.
dashboard/pages/                 Seven public sections. Only these files are routes.
dashboard/components/            Shared widgets.
dashboard/*_data.py              Turns analytics results into cards, charts, and notes.
dashboard/legacy_pages/          Retained upload and settings modules. Not in the sidebar.
src/analytics/                   Measures. They do not read files or draw charts.
src/data/                        Schema, inspection, SQLite load, and cleaning.
src/config.py                    Paths and logging. Does not create dataset files.
tests/                           pytest modules for analytics, pages, and data scripts.
```

Streamlit 1.68 treats every Python file under `dashboard/pages/`, other than `__init__.py`, as a route beside `app.py`. Upload, data-management, and settings modules stay in `dashboard/legacy_pages/` so they are not routes. The public shell does not import them. `.streamlit/config.toml` sets `showSidebarNavigation = false`, so the navy sidebar is the only navigation.

`dashboard/app.py` imports the canonical loader, the layout, and `dashboard.pages`. It does not import a forecasting module.

## Dashboard pages

`dashboard/pages/__init__.py` maps the sidebar labels to render functions:

| Label | Module |
| --- | --- |
| Overview | `dashboard/pages/overview.py` |
| Sales | `dashboard/pages/sales.py` |
| Products | `dashboard/pages/products.py` |
| Customers | `dashboard/pages/customers.py` |
| Regions | `dashboard/pages/regions.py` |
| Discounts | `dashboard/pages/discounts.py` |
| Shipping | `dashboard/pages/shipping.py` |

Each page renders a heading, the shared order-date filter, KPI cards, charts, tables, a reading, and CSV downloads. The page does not recalculate totals on its own. It asks the matching `dashboard/*_data.py` builder, and that builder calls `src/analytics/`.

When the selected dates contain no lines, the page keeps its title and filters, shows one shared notice from `dashboard/components/empty_selection.py`, and hides charts, rankings, and diagnostic conclusions.

## Analytics modules

`src/analytics/` does not import Streamlit or Plotly, and it does not open the CSV.

| Module | Responsibility |
| --- | --- |
| `input.py` | Checks types on a copy of the table. Non-finite sales and profit become missing on that copy. Rows are not dropped. |
| `aggregates.py` | Line totals, order counts, paired margin, profit contribution, currency formatting, and period buckets. |
| `sales.py` | Sales by period, growth, and segment. |
| `products.py` | Category, subcategory, product, loss-making products, and concentration. |
| `customers.py` | Customer totals, repeat purchase, and RFM heuristics. |
| `regions.py` | Country, region, state, and city totals. |
| `discounts.py` | Discount rates, default bands, and observed profit. |
| `shipping.py` | Ship mode and order-to-shipment duration. |
| `explanations.py` | Short readings: facts, meanings, and follow-up questions. |
| `capabilities.py` | Which canonical columns are present. |
| `eda.py` | A text summary of the cleaned lines. |

`ExplanationThresholds` withholds a comparison when a group has fewer than five lines, and it uses a 15% sales-share and a 5-point margin gap before offering a margin gap for investigation. Those cutoffs decide which sentences appear. They are not a statistical test. Loss lists still include groups below five lines.

## Data processing and aggregation

The canonical grain is one row per order line.

1. `canonical_loader.py` reads the cleaned CSV as text and maps headers through `src/data/schema.py`.
2. Required fields are `order_date` and `sales`. A missing file, an empty file, or a failed validation returns a short message. The message does not include the file path.
3. `validate_analytics_frame` copies the frame. Dates must already be datetimes. Measures must already be numeric. Non-finite sales and profit are treated as unrecorded. They are not replaced with zero.
4. `summarise_lines` sums finite sales, sums finite profit, counts distinct `order_id` and `customer_id` values, and calculates a paired margin.
5. Grouped tables keep each group’s recorded sales and profit. The margin column uses only lines in that group that have both values.
6. Currency is formatted after the sum, to the nearest cent, with half a cent away from zero. Lines are not rounded before they are added.

The date filter lives in `slice_by_order_date`. Both ends are included. Lines with no order date are left out. The widget in `dashboard/components/filters.py` uses one session key, `shared_order_dates`, on every public page. A new session selects the earliest and latest recorded order dates. **Reset to full date range** restores that span.

## Database interaction

The public dashboard does not open a database.

`data/superstore.db` is a local SQLite file. `src/data/create_database.py` can load `data/raw/superstore.csv` into a `raw_superstore` table. `src/data/clean_dataset.py` reads that table, writes `data/processed/superstore_cleaned.csv`, and can store cleaned rows back into SQLite. `src/config.py` points at `data/superstore.db` unless `SUPERSTORE_DB_PATH` is set. `*.db` is gitignored.

Those scripts are a preparation path. After the cleaned CSV exists, `streamlit run dashboard/app.py` does not need the database.

## Shared dashboard components

`dashboard/components/__init__.py` exposes the public widget names, and it loads each one on first use. That keeps `dashboard.overview_data` importable on its own. `overview_data` needs an empty-date constant from this package, and the chart module needs `ChartSeries` from `overview_data`. Importing every widget at package import time closed that cycle.

| Module | Role |
| --- | --- |
| `charts.py` | `render_chart_slot` for an empty card, and `render_series_chart` for one Plotly figure built from a `ChartSeries`. |
| `empty_selection.py` | Shared empty-date and empty-filter notes. |
| `filters.py` | Shared order-date control. |
| `kpi.py` | KPI cards. |
| `header.py` | Section heading. |
| `insight.py` | The short reading under the cards. |
| `tables.py` | Data tables. |
| `export.py` | CSV downloads. |
| `sidebar.py` | `PUBLIC_NAVIGATION` and the sidebar. The seven labels match `PUBLIC_PAGES`. |

`ChartSeries` is defined in `dashboard/overview_data.py`. The chart functions draw it. They do not aggregate the table.

## Testing structure

Tests live in `tests/` and are collected by pytest (`pythonpath = ["."]` in `pyproject.toml`).

| Area | Examples |
| --- | --- |
| Public shell | `test_public_dashboard.py`, `test_dashboard_architecture.py`, `test_dashboard_imports.py` |
| Page behaviour | `test_executive_overview.py`, `test_sales_dashboard.py`, `test_product_dashboard.py`, `test_customer_dashboard.py`, `test_regional_dashboard.py`, `test_discount_dashboard.py`, `test_shipping_dashboard.py` |
| Shared behaviour | `test_shared_date_filter.py`, `test_empty_date_presentation.py`, `test_dashboard_integration.py` |
| Measures | `test_sales_analytics.py`, `test_product_analytics.py`, `test_customer_analytics.py`, `test_regional_analytics.py`, `test_discount_analytics.py`, `test_shipping_analytics.py`, `test_partial_profit_margin.py`, `test_profit_contribution.py`, `test_customer_contribution.py`, `test_explanations.py` |
| Data scripts | `test_schema.py`, `test_file_loader.py`, `test_clean_dataset.py`, `test_eda.py`, `test_feature_engineering.py` |
| Retained upload modules | `test_upload_workflow.py`, `test_upload_acceptance.py` |

`test_dashboard_imports.py` starts a fresh Python process and imports `dashboard.overview_data` before any other dashboard module. It also imports `dashboard.pages` and `dashboard.app`.

Run the suite from the project root:

```powershell
$env:PYTHONDONTWRITEBYTECODE = "1"
.\.venv\Scripts\python.exe -m pytest -p no:cacheprovider
```

## Data flow

```text
data/raw/superstore.csv
        │
        │  optional: python -m src.data.create_database
        ▼
data/superstore.db              raw_superstore table
        │
        │  optional: python -m src.data.clean_dataset
        ▼
data/processed/superstore_cleaned.csv
        │
        │  dashboard/app.py at startup
        ▼
canonical frame in the Streamlit session
        │
        │  shared order-date slice
        ▼
src/analytics  →  dashboard/*_data.py  →  components  →  browser
```

The two `python -m` commands are how the preparation scripts are started. They are not required on every dashboard launch. The app reads only the cleaned CSV.

CSV downloads are built from the tables already on the page. They do not modify `superstore_cleaned.csv` or the SQLite file.
