# Superstore Analytics

![Python 3.14](https://img.shields.io/badge/Python-3.14-3776AB)
![Streamlit 1.68.0](https://img.shields.io/badge/Streamlit-1.68.0-FF4B4B)
![pandas 2.3.3](https://img.shields.io/badge/pandas-2.3.3-150458)
![Plotly 7.2.0](https://img.shields.io/badge/Plotly-7.2.0-3F4F75)

A local retail business-intelligence dashboard for the Sample Superstore order book. The application is descriptive, diagnostic, and explanatory. It reads recorded order lines, compares them, and states what those figures show.

It does not forecast demand, train a model, score future customers, or recommend a price. It does not sign a user in, accept an upload in the public shell, or publish the dashboard to a host.

The in-app title is **Retail Analytics**. The dataset label in the sidebar is **Sample Superstore**.

## Overview

One row in the cleaned table is one order line. Several lines can share one order. The public shell loads `data/processed/superstore_cleaned.csv`, validates it, and opens one of seven sections. Every section uses the same order-date range.

On the full recorded range the headline figures are:

| Measure | Value |
| --- | --- |
| Order lines | 9,994 |
| Orders | 5,009 distinct order ids |
| Sales | $2,297,200.86 |
| Profit | $286,397.02 |
| Profit margin | 12.5% (12.47% before one-decimal display) |
| Average order value | $458.61 |
| Average discount | 0.156203 |
| Order dates | 3 January 2014 through 30 December 2017 |
| Missing profit | 0 lines |

Definitions, including how margin behaves when profit is missing, are in [docs/DATA_AND_METHODOLOGY.md](docs/DATA_AND_METHODOLOGY.md).

## Business problem

A category can lead sales and still be a weak profit story. A discount can sit beside a loss without causing it. A ship-mode average can look like a delivery promise when it is only the gap between order date and ship date. Customer names in this file are dataset labels, not identified people.

The dashboard keeps those distinctions on the page: shared dates, explicit definitions, and CSV downloads of the figures already shown.

## Dashboard sections

The sidebar lists only these seven sections. `.streamlit/config.toml` hides Streamlit’s own page list.

| Section | What it shows |
| --- | --- |
| Overview | Sales, profit, margin, orders, average order value, and average discount, plus monthly sales and profit trends and category and region comparisons. |
| Sales | Movement by day, month, quarter, or year, with period growth and calendar-month and calendar-quarter patterns. The order count is labelled Unique Orders. |
| Products | Category, subcategory, and product sales, profit, and margin, including products with profit below zero and how concentrated product sales are. |
| Customers | Identified customers, repeat purchase, and RFM segments scored on the selected dates. Contribution percentages use every customer in that date range. |
| Regions | Recorded country, region, state, and city names. Place names are not checked against a gazetteer. |
| Discounts | Recorded discount rates and bands, with the profit observed in each band. The page does not claim that a discount caused that profit. |
| Shipping | Ship mode and order-to-shipment duration in calendar days from order date to ship date. That duration is not a delivery time. |

Each section has KPI cards, a short reading, Plotly charts, and a CSV download. Downloads do not write the source file. A date range with no order lines keeps the page title and filters, shows a shared empty-date notice, and hides charts and rankings that would otherwise show zeros.

## Analytical capabilities

- Order-line grain, with orders counted as distinct `order_id` values.
- Inclusive order-date filter shared by all seven sections. Dates outside the recorded span are not offered. A reversed range is rejected.
- Paired profit margin: a line enters the margin only when both sales and profit are recorded. Missing or non-finite profit is not treated as zero.
- Profit contribution is withheld when selected profit is zero or negative.
- Customer RFM is a historical heuristic on the selected orders. It is not a prediction.
- Discount bands describe recorded rates. They are not a causal model.
- Shipping duration is one value per order when the order’s dates are consistent.
- Explanatory sentences state facts, a reading, and a follow-up question. Comparisons are withheld for very small groups. They are not significance tests.

## Technology

| Layer | Choice |
| --- | --- |
| Language | Python 3.14 or newer. The pins below were validated on Python 3.14.1. |
| Interface | Streamlit 1.68.0 |
| Tables | pandas 2.3.3 and NumPy 2.5.5 |
| Charts | Plotly 7.2.0 |
| Tests | pytest 8 or newer |

`requirements-dashboard.txt` pins the four runtime packages. That file is enough to start the dashboard. `pyproject.toml` also lists libraries used by retained data and local tooling. The public entry point, `dashboard/app.py`, does not import them.

## Architecture

```text
data/processed/superstore_cleaned.csv
        │
        ▼
dashboard/canonical_loader.py     validate columns and types
        │
        ▼
dashboard/pages/                  one of seven sections
        │
        ▼
dashboard/*_data.py               choose figures for the selected dates
        │
        ▼
src/analytics/                    calculate totals, groups, and readings
        │
        ▼
dashboard/components/             KPI cards, Plotly charts, tables, CSV
```

The running dashboard does not query `data/superstore.db`. That SQLite file is an optional local copy produced by the data scripts. Detail is in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Dataset

The original Sample Superstore extract is a fictitious retail teaching table: 9,994 order lines and 21 columns, from Row ID through Profit. Order dates run from 3 January 2014 to 30 December 2017, so 2014 and 2017 are partial years.

This repository does not contain the CSV. Redistribution rights have not been established. Do not commit the CSV files, do not add a public download link, and do not upload them to a host. Obtain a copy yourself. Both `data/**/*.csv` and `*.db` are listed in `.gitignore`.

| File | Role |
| --- | --- |
| `data/raw/superstore.csv` | Original file you supply. The dashboard does not read it. |
| `data/processed/superstore_cleaned.csv` | The only table the dashboard reads. |
| `data/superstore.db` | Optional SQLite copy used by the preparation scripts. The dashboard does not open it. |

The cleaned table used by the app has 20 analysis columns. Row ID is not carried forward. Preparation and metric rules are in [docs/DATA_AND_METHODOLOGY.md](docs/DATA_AND_METHODOLOGY.md).

## Installation

These commands are for Windows PowerShell, from the project root. Python 3.14 or newer must already be installed. The requirements file cannot install Python.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dashboard.txt
```

If activation is blocked by the execution policy, start the app with the virtual environment’s interpreter instead of activating the environment. The commands below do that.

Tests need pytest. This install also brings in the packages declared in `pyproject.toml`. The dashboard still does not use them:

```powershell
python -m pip install -e ".[dev]"
```

Place the cleaned table at `data/processed/superstore_cleaned.csv` before starting the app. The loader does not download it and does not overwrite it. A missing, empty, or invalid file stops the page with a short message and does not invent rows.

## Run the dashboard

```powershell
.\.venv\Scripts\python.exe -m streamlit run dashboard/app.py
```

`streamlit` is not on the system PATH unless you activate the virtual environment first. After activation, this is the same command:

```powershell
streamlit run dashboard/app.py
```

Streamlit serves the app on your machine, normally at <http://localhost:8501>. This command does not deploy it. There is no public URL.

## Tests

From the project root, after the development install:

```powershell
$env:PYTHONDONTWRITEBYTECODE = "1"
.\.venv\Scripts\python.exe -m pytest -p no:cacheprovider
```

Local validation on 10 December 2026, commit `dfe5aed`, reported **334 passed, 0 failed, and 1 skipped**. The skip is a PostgreSQL security test that runs only when a database URL is configured. That test belongs to separate, uncommitted identity work sitting in this working tree. A checkout of the release commit alone does not include those files, so its count can differ. Run the command above and read the result for the tree you have.

Upload tests exercise retained modules under `dashboard/legacy_pages/`. The public sidebar does not offer upload.

## Screenshots

The images below were captured from the local app on 8 December 2026. Each desktop frame is the top of that section at 1680 × 1050 CSS pixels, with the sidebar open and the full recorded dates selected. They are photographs of the running pages. Later wording changes, such as the paired-margin definition, sit in expanders and notes that are outside these frames. The seven sections were checked again in the browser after the release commit. These PNG files were not recaptured then.

![Executive Overview for 3 January 2014 through 30 December 2017](docs/screenshots/01-overview.png)

![Sales Analytics for the full date range](docs/screenshots/02-sales.png)

![Product Analytics for the full date range](docs/screenshots/03-products.png)

![Customer Analytics for the full date range](docs/screenshots/04-customers.png)

![Regional Analytics at geographic level Region](docs/screenshots/05-regions.png)

![Discount Analytics for the full date range](docs/screenshots/06-discounts.png)

![Shipping Analytics for the full date range](docs/screenshots/07-shipping.png)

At 390 × 844 CSS pixels the KPI cards stack. The phone set below is Overview and the open navigation. Sales, Products, Customers, Regions, Discounts, and Shipping were not photographed at this width.

![Mobile Executive Overview](docs/screenshots/08-mobile-overview.png)

![Mobile navigation for the seven sections](docs/screenshots/09-mobile-navigation.png)

Capture settings and the figures a new shot should show are in [docs/screenshots/capture-checklist.md](docs/screenshots/capture-checklist.md).

## Limitations

- The table is a fictitious teaching extract. It is not a live retail system, and it is not licensed for redistribution with this code.
- 2014 begins on 3 January and 2017 ends on 30 December. Year totals are not full calendar years.
- Profit is the recorded column. The app does not calculate it from cost. This cleaned file has no missing profit; other files can.
- Discount figures are observational. They do not estimate what profit would have been without the discount.
- RFM labels are heuristics for the customers in the selected dates. They are not a propensity model.
- Shipping duration is not transit time to the customer, and it is not a late-delivery flag.
- Geography is the text on the line. It is not geocoded.
- There is no login, no hosted database for the public app, and no deployment.

## Roadmap

Work that would extend this portfolio without turning it into a forecasting product:

- Recapture the five desktop sections that sit below the current frames, and add phone-width shots for the sections that do not have one.
- A short written case study that uses only the figures the dashboard already calculates.
- Clearer notes on partial years when a reader compares 2014 or 2017 with 2015 or 2016.

Authentication, a public API, and a hosted deployment are outside this release. Forecasting and machine learning are not planned for this application.

## License

Original project code is licensed under the MIT License. The terms are in [LICENSE](LICENSE). Copyright 2026 Tsegazeab.

The Sample Superstore dataset is not covered by that licence. It remains subject to the source’s own terms. The MIT licence does not grant the right to redistribute the dataset.
