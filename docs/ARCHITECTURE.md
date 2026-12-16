# Architecture

Superstore Analytics is a local Streamlit application. It shows descriptive, diagnostic, and explanatory figures for one retail order-line table. This document describes the code that the public dashboard uses. It does not describe a login, an API, or a deployed service. Those are not part of `dashboard/app.py`.

Retailer upload steps for end users are in [RETAILER_UPLOAD.md](RETAILER_UPLOAD.md). A tracked fictional demo CSV is documented in [data/demo/README.md](../data/demo/README.md).

## Application structure

```text
dashboard/app.py                 Entry point. Opens one section or the upload screen.
dashboard/canonical_loader.py    Reads and validates the cleaned sample CSV.
dashboard/layout.py              Theme and sidebar.
dashboard/state.py               The one active dataset for this session, plus cache keys.
dashboard/upload_page.py         Upload, mapping, validation, preview, and publication.
dashboard/pages/                 Seven public sections. Only these files are routes.
dashboard/components/            Shared widgets. The sidebar lives in components/sidebar.py.
dashboard/*_data.py              Turns analytics results into cards, charts, and notes.
dashboard/legacy_pages/          Retained screens, including a standalone upload entry. Not routes.
src/analytics/                   Measures. They do not read files or draw charts.
src/data/                        Schema, file reading, validation, cleaning, and the optional SQLite path.
src/config.py                    Paths and logging. Does not create dataset files.
tests/                           pytest modules for analytics, pages, and data scripts.
```

Streamlit 1.68 treats every Python file under `dashboard/pages/`, other than `__init__.py`, as a route beside `app.py`. The upload screen stays in `dashboard/upload_page.py`. A standalone copy of that screen also lives in `dashboard/legacy_pages/data_upload.py`. Neither file is under `dashboard/pages/`, so neither becomes an eighth route. Data-management and settings stay in `dashboard/legacy_pages/` for the same reason. `.streamlit/config.toml` sets `showSidebarNavigation = false`, so the navy sidebar is the only navigation.

`dashboard/app.py` imports the canonical loader, the layout, and `dashboard.pages`. It imports `dashboard.upload_page` only after **Upload retailer data** is chosen. It does not import a forecasting module.

## Active dataset and retailer upload

A browser session holds one active table. A new session loads the cleaned Sample Superstore CSV through `publish_canonical_dataset()` when `data/processed/superstore_cleaned.csv` is present, and stores a copy on `st.session_state["active_dataset"]`. The sample file itself is cached for the process with `st.cache_data`. Each session receives its own copy. Retailer rows are not put in that cache. If that file is missing or cannot be validated, the session starts with no dataset. The page shows the loader message and says that no substitute dataset was loaded. **Upload retailer data** stays available. The app does not open another file in the sample's place.

The sidebar radio lists the seven sections. Under the dataset indicator, **Upload retailer data** sets `show_retailer_upload`. The main area then renders `render_upload_page()` instead of the selected section. **Back to the seven sections**, or a change of section, clears that flag. The seven labels do not change.

The upload screen runs five steps:

1. **Upload.** `src/data/file_loader.py` reads CSV or `.xlsx` into text cells. The source bytes are not rewritten. `.xls` is implemented behind `xlrd` 2.0.1 or newer. That package is not installed and is not a project dependency, so `.xls` is not available. `.xlsx` needs `openpyxl`, which is pinned in `requirements-dashboard.txt`.
2. **Map.** `src/data/schema.py` suggests a field from an exact alias after case and separator normalisation. Ambiguous headers and two columns that match one field stay unmapped until the user confirms a choice. `src/data/upload_workflow.py` rejects a second column aimed at a field that is already taken. Optional columns may stay unmapped. `order_date` and `sales` are required. `order_id` and `profit` are conditional. The other canonical fields, including `cost`, are optional.
3. **Validate.** `validate_retail_quality()` returns errors, warnings, and informational notices. Errors block publication. Warnings block it until **I have reviewed the warnings and accept them** is ticked. Informational notices do not block it. The input frame is not mutated, and rows are not dropped. The findings can be downloaded as CSV text. `row_position` in that CSV is zero-based. Text that would start a spreadsheet formula is prefixed with an apostrophe; a plain negative number is not. Nothing in that export is written to disk.
4. **Preview.** The screen shows the original columns and the canonical copy, including interpreted dates. The canonical table is a transformed copy.
5. **Confirm.** **Publish for the next phase** calls `stage_pending_publication()` and then `activate_pending_publication()`. Activation checks the canonical frame again with the same quality rules. A stored status does not override that check. Blocking errors stop activation, warnings still need the acceptance flag, and informational notices do not. The call then copies the canonical frame into `active_dataset`, marks it as a retailer upload, and clears the analytics cache and saved filters. That replaces the session's active dataset. A later rerun of `publish_canonical_dataset()` leaves that retailer dataset in place. It does not write the sample CSV, the processed file, or SQLite.

The sidebar indicator, from `describe_active_dataset()`, shows the dataset title, name, row count, column count, order-date range when `order_date` has values, and the type. It does not include source cells. When the active dataset is a retailer upload, **Restore Sample Superstore** calls `restore_sample_dataset()`. That reads the cleaned CSV again, copies it into the session, drops the staged upload, and clears the same cache and filters. The upload screen has the same button.

`clear_dataset_view()` replaces `analytics_cache` and removes remembered filter keys, including keys kept for navigation and the page filter widgets. The date widget key also includes a hash of the dataset id, so a new dataset starts on its own earliest and latest order dates rather than the previous dataset's range.

Each of the seven pages calls `get_active_dataset()` and passes `dataset.frame` to its builder. The builder calls `src/analytics/`. `src/analytics/capabilities.py` decides which analyses the columns support. A page whose capability is missing stays open and explains the missing fields. It does not fill those measures with zero.

### Session limits

Streamlit `session_state` is the boundary. It follows one browser session, not a user account. This app has no login on the public dashboard. Two people who share that session share its dataset. Two separate sessions do not. A new session starts on Sample Superstore when that file loads, and starts empty when it does not. Closing the session drops the upload. Nothing here is a shared catalog, a saved workspace, or multi-tenant isolation.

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
| `sidebar.py` | `PUBLIC_NAVIGATION`, the seven-section radio, the active-dataset indicator, **Upload retailer data**, and **Restore Sample Superstore** when a retailer file is active. The seven labels match `PUBLIC_PAGES`. |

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
| Upload, validation, and session switching | `test_upload_workflow.py`, `test_upload_acceptance.py`, `test_upload_preview.py`, `test_file_loader.py`, `test_schema.py`, `test_quality.py`, `test_active_dataset.py` |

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
        │  new session, or Restore Sample Superstore
        ▼
active dataset in this Streamlit session
        ▲
        │  Publish for the next phase
        │
retailer CSV or .xlsx  →  map  →  validate  →  preview
        held in session memory; not written to the sample files

active dataset
        │
        │  shared order-date slice for that dataset
        ▼
src/analytics  →  dashboard/*_data.py  →  components  →  browser
```

The two `python -m` commands are how the preparation scripts are started. They are not required on every dashboard launch. The app reads the cleaned CSV for the sample dataset. A published retailer table is the session copy produced by the upload screen. It is not saved beside the cleaned CSV.

CSV downloads are built from the tables already on the page. They do not modify `superstore_cleaned.csv`, an uploaded file, or the SQLite file.
