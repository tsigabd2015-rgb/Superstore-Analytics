# Retail Analytics

![Python 3.14.1](https://img.shields.io/badge/Python-3.14.1-3776AB)
![Streamlit 1.68.0](https://img.shields.io/badge/Streamlit-1.68.0-FF4B4B)
![pandas 2.3.3](https://img.shields.io/badge/pandas-2.3.3-150458)
![Plotly 7.2.0](https://img.shields.io/badge/Plotly-7.2.0-3F4F75)

A local business-intelligence dashboard for one retail order book. It answers where sales and profit come from, which products lose money, how often customers buy again, where orders are recorded, how discounts sit next to profit, and how long orders take to leave the warehouse.

The work is descriptive, diagnostic, and explanatory retail analytics. It reads recorded orders, compares periods, and explains what the figures show. It does not forecast demand, train a model, sign a user in, or accept an uploaded file. The dashboard runs on your machine. It is not publicly deployed.

## Dashboard preview

The screenshots below were captured from the local Streamlit app on 8 December 2026. Each desktop frame is the top of that section at 1680 × 1050 CSS pixels, with the sidebar open and the full recorded order dates selected. They are photographs of the running pages, not mockups.

Overview is the management snapshot: six KPI cards, a one-sentence reading of category and region, and the monthly sales and profit trends.

![Executive Overview for 3 January 2014 through 30 December 2017, with sales of $2,297,200.86, profit of $286,397.02, a 12.5% margin, 5,009 orders, and monthly sales and profit trends](docs/screenshots/01-overview.png)

## Shared date filter

Every section uses one order-date control. Changing the range on one page updates the other six. **Reset to full date range** returns 3 January 2014 through 30 December 2017. A new session opens on that full span. An unfinished selection asks for both dates, and a reversed range is rejected. The widget does not offer dates outside the recorded orders.

On that full range, Stage 3D quality assurance and the 8 December 2026 screenshot review both matched the Overview cards to the analytics functions:

| Measure | Value | How it is defined |
| --- | --- | --- |
| Sales | $2,297,200.86 | Sum of line sales |
| Profit | $286,397.02 | Sum of line profit |
| Profit margin | 12.5% | Total profit / total sales (12.47% before one-decimal display) |
| Orders | 5,009 | Distinct order ids, not line counts |
| Average order value | $458.61 | Total sales / distinct orders |
| Average discount | 0.156203 | Unweighted mean of line discount rates, including zeros |
| Order lines | 9,994 | One row is one order line |

A narrow check, 15–31 January 2015, kept one shared range across Overview and Sales: 20 lines, sales $11,023.42, profit −$1,926.96, 13 orders. Reset restored the full-range figures above.

2014 and 2017 do not cover 1 January through 31 December, so those years stay partial. Customer names in the file are dataset labels, not identified people.

## Dashboard features

The sidebar is Overview, Sales, Products, Customers, Regions, Discounts, and Shipping. Each section has KPI cards, a short insight, Plotly charts, and a CSV download of the figures for the selected dates. Downloads do not write the source file. Lower charts continue below the 1050px frame on Products, Customers, Regions, Discounts, and Shipping. Those charts were on the page when the shots were taken. They are not inside these images.

### Overview

The management snapshot: sales, profit, margin, orders, average order value, and average discount, plus sales and profit trends and category and region comparisons. The preview above is this section.

### Sales

How sales and profit move by day, month, quarter, or year, with period growth and calendar-month and calendar-quarter seasonality. The default grain is Monthly and the default comparison is Month-over-month. Sales labels the order count Unique Orders. Overview labels the same count Total Orders. Both showed 5,009 on the full range.

![Sales Analytics for the full date range, Monthly grain, month-over-month growth, total sales $2,297,200.86, total profit $286,397.02, and 5,009 unique orders](docs/screenshots/02-sales.png)

### Products

Category, subcategory, and product sales, profit, and margin, including loss-making products and how concentrated product sales are. The defaults are all categories, 10 products, and an 80% sales-concentration threshold. The full range shows 1,862 distinct products, 3 categories, and 301 products with profit below zero.

![Product Analytics for the full date range, with 1,862 distinct products, 3 categories, and 301 loss-making products](docs/screenshots/03-products.png)

### Customers

Identified customers, repeat purchase, order value, and RFM segments for the selected dates. With no segment filter and 10 customers shown, the full range has 793 identified customers and 781 with more than one order (98.5%). Attributed sales are $2,297,200.86.

![Customer Analytics for the full date range, with 793 identified customers and 781 repeat customers](docs/screenshots/04-customers.png)

### Regions

Recorded country, region, state, and city names. Place names are not verified as real-world locations. The default geographic level is Region, with 10 locations shown. The full range has 1 country, 4 regions, 49 states, and 531 distinct city names. Missing-geography sales are $0.00. City rankings stay as city and state.

![Regional Analytics at geographic level Region, with 1 country, 4 regions, 49 states, and 531 cities](docs/screenshots/05-regions.png)

### Discounts

Recorded discount rates, bands from no discount through very high, and the profit observed in each band. The full range has a median discount of 0.2. 5,196 lines are discounted (52.0%), across 2,954 orders. 4,798 lines have a zero discount. None are missing or invalid. Discount bands describe recorded profit. They do not show that a discount caused that profit.

![Discount Analytics for the full date range, with an average discount of 0.156203, a median of 0.2, and 5,196 discounted lines](docs/screenshots/06-discounts.png)

### Shipping

Ship mode and order-to-shipment duration, including a same-day share and orders missing a usable duration. The default duration threshold is 2 calendar days. All 5,009 orders have one valid order-to-ship duration. The average is 3.96 calendar days, the median is 4, and same-day shipment is 5.0% of orders. Shipping duration is calendar days from order date to ship date. It is not a delivery time.

![Shipping Analytics for the full date range, with an average order-to-shipment duration of 3.96 calendar days and a same-day share of 5.0%](docs/screenshots/07-shipping.png)

## Responsive layout

At 390 × 844 CSS pixels the page does not scroll sideways. KPI cards stack in one column. The sidebar starts expanded because the page config asks for that. Collapsing it is the control in the sidebar header. These two shots are the phone-width Overview and the open navigation. The other five sections were not captured at this width.

![Mobile Executive Overview with stacked KPI cards, the full date range, and Total Sales, Total Profit, and Profit Margin](docs/screenshots/08-mobile-overview.png)

![Mobile sidebar listing Overview, Sales, Products, Customers, Regions, Discounts, and Shipping for 9,994 order lines](docs/screenshots/09-mobile-navigation.png)

## Why this exists

A category can lead sales and still be a weak profit story. A discount can sit next to a loss without being the cause. A ship-mode average can look like a delivery promise when it is only the gap between order date and ship date.

This dashboard keeps those distinctions visible. Every public section uses the same order-date range, the same currency formatting, and measures already defined in the analytics modules.

## Stack and architecture

| Layer | Choice |
| --- | --- |
| Language | Python 3.14.1. The project requires Python 3.14 or newer. |
| Interface | Streamlit 1.68.0 |
| Tables | pandas 2.3.3 and NumPy 2.5.5 |
| Charts | Plotly 7.2.0 |

`requirements-dashboard.txt` pins those four packages. `requirements.txt` still lists a wider set used by retained modules that `dashboard/app.py` does not import.

```text
dashboard/app.py
    loads data/processed/superstore_cleaned.csv
    validates columns and types
    renders the shared sidebar
    opens one of the seven sections

dashboard/pages/          section layout
dashboard/components/     charts, date filter, KPIs, insight, CSV export
src/analytics/            sales, profit, margin, discount, customer, region, and shipping measures
src/data/schema.py        column mapping and validation
```

Streamlit 1.68 would treat every Python file under `dashboard/pages/`, other than `__init__.py`, as its own route. Upload, data-management, and settings modules live in `dashboard/legacy_pages/` so they are not routes. The public shell does not import them. `.streamlit/config.toml` hides Streamlit’s own page list, so the navy sidebar is the only navigation.

## Install and run

From the project root, with Python 3.14:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dashboard.txt
```

That install is enough to start the dashboard. `dashboard/app.py` adds the repository root to its import path.

The full test suite also needs the development extra:

```powershell
python -m pip install -e ".[dev]"
```

Start the app only after the cleaned table is in place:

```powershell
streamlit run dashboard/app.py
```

If `streamlit` is not on PATH, use the virtual environment’s interpreter:

```powershell
.\.venv\Scripts\python.exe -m streamlit run dashboard/app.py
```

Streamlit serves it on your machine. This command does not deploy it. There is no public URL for this dashboard.

## Data you need to supply

This repository does not contain the Sample Superstore file. Redistribution rights have not been established. Do not commit the CSV files, do not add a public download link for them, and do not upload them to a host.

Obtain a copy yourself.

| File | Role |
| --- | --- |
| `data/raw/superstore.csv` | Original file you supply. The dashboard does not read it. |
| `data/processed/superstore_cleaned.csv` | The only table the dashboard reads. |

The expected cleaned table has 9,994 order lines and order dates from 3 January 2014 through 30 December 2017. Both CSV patterns are listed in `.gitignore`. The application does not download the file and does not overwrite it.

At startup the loader reads the cleaned CSV as text, maps columns through `src/data/schema.py`, and validates the table before any chart is drawn. Order date and sales are required. A missing file, an empty file, or a failed validation stops the page with a short message and does not invent a dataset. The message does not include the file path.

The file used here matches the familiar fictitious Superstore extract published by Tableau as sample teaching data. That publication was not found to grant permission to copy the file into this repository or into a public application.

## Licensing

Original project code is licensed under the MIT License. The terms are in [LICENSE](LICENSE).

The Sample Superstore dataset is not covered by that licence. It is subject to separate licensing and redistribution restrictions, described above. The MIT licence does not grant rights to redistribute the dataset.

## Quality assurance

Stage 3D, on 8 December 2026, exercised all seven sections in the browser, the shared date filter, CSV downloads, and desktop, 768px, and 390px layouts. Navigation produced no exceptions. A day with no orders, 8 January 2014, showed “Unavailable” and did not raise. Dataset hashes were unchanged after the review.

The same day’s screenshot review re-read the full-range Overview cards and the 15–31 January 2015 shared range from the running app. Those checks matched the figures in this README. The nine images above are the files saved from that review.

Automated checks from the Stage 3D review:

| Suite | Result |
| --- | --- |
| Public dashboard and descriptive analytics, 213 tests | Exit code 0 |
| Product, customer, discount, shipping, and integration tests re-run after the currency-format fix, 28 tests | Exit code 0 |

Identity tests were outside that public suite and were not part of the pass count.

Reproduce the public suite from the project root after the development install:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_public_dashboard.py tests/test_dashboard_architecture.py tests/test_executive_overview.py tests/test_sales_dashboard.py tests/test_product_dashboard.py tests/test_customer_dashboard.py tests/test_regional_dashboard.py tests/test_discount_dashboard.py tests/test_shipping_dashboard.py tests/test_dashboard_integration.py tests/test_shared_date_filter.py tests/test_analytics_foundation.py tests/test_sales_analytics.py tests/test_product_analytics.py tests/test_customer_analytics.py tests/test_regional_analytics.py tests/test_discount_analytics.py tests/test_shipping_analytics.py tests/test_schema.py tests/test_eda.py tests/test_clean_dataset.py tests/test_feature_engineering.py tests/test_file_loader.py tests/test_upload_workflow.py tests/test_upload_acceptance.py tests/test_config.py
```

Upload tests in that command exercise retained upload modules. They do not expect upload in the sidebar.

## Project layout

```text
dashboard/app.py                 Local entry point
dashboard/canonical_loader.py    Cleaned CSV loader and validation
dashboard/pages/                 Seven sections
dashboard/components/            Shared charts, date filter, KPIs, insight, export
dashboard/legacy_pages/          Retained pages, not in the sidebar
docs/screenshots/                Local captures of the seven sections and the phone layout
requirements-dashboard.txt       Pinned packages for this dashboard
requirements.txt                 Wider local ranges, unchanged
src/analytics/                   Descriptive, diagnostic, and explanatory measures
src/data/                        Schema, cleaning, and file loading
data/raw/                        Original file, not committed
data/processed/                  Cleaned table, not committed
```

## Scope

This is a portfolio piece for people who need a careful reading of one retail table: shared filters, explicit definitions, and checks against the same measures the pages display. It does not include a login, a hosted database, or a public deployment.
