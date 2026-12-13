# Superstore Analytics

![Python 3.14](https://img.shields.io/badge/Python-3.14-3776AB)
![Streamlit 1.68.0](https://img.shields.io/badge/Streamlit-1.68.0-FF4B4B)
![pandas 2.3.3](https://img.shields.io/badge/pandas-2.3.3-150458)
![Plotly 7.2.0](https://img.shields.io/badge/Plotly-7.2.0-3F4F75)

A local retail business-intelligence dashboard for the Sample Superstore order book. The application is descriptive, diagnostic, and explanatory. It reads recorded order lines, compares them, and states what those figures show.

It does not forecast demand, train a model, score future customers, or recommend a price. It does not sign a user in, and it does not publish the dashboard to a host.

A new browser session opens the Sample Superstore table. From the sidebar, that same session can instead use a retailer's CSV or `.xlsx` file. The file stays in memory for the session. It is not written over the sample files, and it is not kept for the next session. The in-app title is **Retail Analytics**. The sidebar names the dataset in use, for example **Active dataset: Sample Superstore** or **Active dataset: Retailer upload — sales_2026.xlsx**.

## Overview

One row is one order line. Several lines can share one order. A new session loads `data/processed/superstore_cleaned.csv`, validates it, and opens one of seven sections. Every section uses the same order-date range for whichever dataset is active in that session.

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

The sidebar lists those seven sections and no eighth page. **Upload retailer data** opens the upload screen in the same session. **Back to the seven sections** returns to the selected page. Choosing another section does the same. The upload screen is not a file under `dashboard/pages/`, so Streamlit does not add it as a public route.

## Uploading a retailer file

The upload screen has five steps: Upload, Map, Validate, Preview, and Confirm.

**Upload.** The screen accepts CSV and Excel `.xlsx`. It shows the file name, format, size, row count, column count, the original column names, and the first rows. An empty file, a missing header, or an unsupported name stops with a short explanation. The uploaded bytes are not rewritten. Legacy Excel `.xls` is not available: the reader asks for `xlrd` 2.0.1 or newer, and that package is not installed and is not a project dependency. `.xlsx` needs `openpyxl`, which is pinned in `requirements-dashboard.txt`.

**Map.** The app suggests a canonical field when the header matches a known name. Matching ignores capitalisation and treats spaces, underscores, hyphens, and slashes as the same character. It does not guess a near miss. A header that could mean more than one field, such as Date or Amount, stays unmapped until you confirm it. If two columns match the same field, neither is used until you choose one. You can change any suggestion, or leave an optional column unmapped. Two columns cannot share one canonical field.

The canonical fields are:

| Role | Fields | What it means |
| --- | --- | --- |
| Required | Order date, sales | The file cannot be published without both. |
| Conditional | Order id, profit | Publication does not require them. Orders, margin, and some other measures do. |
| Optional | Ship date, ship mode, customer, place, product, quantity, discount, and cost | Use them when the file has them. Cost is stored only. It is never turned into profit. |

**Validate.** Each finding is an error, a warning, or an informational notice.

| Severity | What happens |
| --- | --- |
| Error | Blocks publication. Examples include a missing order date or sales value, a date that is not a date, an ambiguous date that was not given a format, and a sales value that is not a number. |
| Warning | The dataset can be published only after you tick **I have reviewed the warnings and accept them**. Examples include negative sales, a bad quantity, an invalid discount, a duplicate line, and an order whose lines disagree. |
| Informational | Does not block publication. Examples include zero sales, a discount above 1, a missing profit, and several lines that share one order id. |

The screen lists the findings separately, with the row, the rule, an explanation, and a recommended action. It also shows how many rows are valid, how many have warnings, and how many have errors. You can download a CSV of the findings. In that file, `row_position` is zero-based; the screen shows the same position plus one. A text cell that would start a spreadsheet formula is prefixed with an apostrophe, and the original characters stay after it. A plain negative number is left unchanged. No row is deleted. A recorded negative profit is kept and is not an error. Profit is not calculated from cost, and a missing profit stays missing.

Dates use **Automatic (unambiguous dates only)** unless you choose `MM/DD/YYYY`, `DD/MM/YYYY`, or `YYYY-MM-DD`. A value such as 02/03/2016 is not guessed. The original text remains visible next to the interpreted date.

**Preview.** One view is the original upload. The other is the canonical table after mapping, dates, and numbers have been read. The canonical view is a transformed copy. The source values remain available for review.

**Confirm.** **Publish for the next phase** makes that canonical table the active dataset for the seven sections in this browser session. Errors hide that button. Warnings require the acceptance tick. Informational notices do not. The sample CSV, the processed file, and the SQLite database are not changed.

The sidebar then shows the active dataset name, row count, column count, order-date range when dates exist, and whether the dataset is Sample Superstore or a retailer upload. It does not show customer names or source cells. While a retailer file is active, **Restore Sample Superstore** loads the cleaned sample again and drops the upload from the session. The upload screen has the same restore action. Switching datasets clears cached results and saved filters, and the date control uses the new dataset's own earliest and latest order dates.

A section whose columns are missing stays open. Measures that can be calculated are shown. Measures that cannot say they are unavailable, or the page explains which fields are missing. Those measures are not shown as zero. Sales needs an order date and sales. Products need sales and a product id, product name, or category. Customers need a customer id, an order date, and sales. Regions need sales and a country, region, state, or city. Discounts need discount and sales. Shipping needs an order date and a ship date or ship mode. Profit needs recorded sales and profit.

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

`requirements-dashboard.txt` pins the packages that run the dashboard: Streamlit, pandas, NumPy, Plotly, and openpyxl. openpyxl is what reads an Excel `.xlsx` upload. Legacy `.xls` is not in that file. `pyproject.toml` also lists libraries used by retained data and local tooling. The public entry point, `dashboard/app.py`, does not import them.

## Architecture

```text
data/processed/superstore_cleaned.csv
        │
        ▼
dashboard/canonical_loader.py     sample table for a new session
        │
        ├──────── retailer CSV or .xlsx, in memory only
        ▼
session active dataset            one table for this browser session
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
| `data/processed/superstore_cleaned.csv` | Optional sample table. A new session loads it when the file is present, and Restore Sample Superstore reads it again. A retailer upload does not replace this file. If the file is missing, the dashboard still opens and no other dataset is substituted. |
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

Place the cleaned table at `data/processed/superstore_cleaned.csv` when you want the Sample Superstore session. The loader does not download it and does not overwrite it. If the file is missing, empty, or invalid, the page says so, loads no substitute table, and still offers **Upload retailer data**.

## Run the dashboard

On Windows, double-click `Start_Superstore_Analytics.bat` in the project root. The script changes to the folder that contains the `.bat` file, so it still finds the project when it is started from another directory. Leave that window open. It prints the local address and Streamlit’s log.

The local dashboard URL is:

<http://localhost:8501>

Streamlit opens that address in the browser. This stays on your machine. The script does not deploy the dashboard, and there is no public URL.

Press Ctrl+C in the startup window to stop the application. The window then says that the dashboard has stopped. If Windows asks `Terminate batch job (Y/N)?`, press Y.

### First-time setup

The script does not install Python or packages. From the project root:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dashboard.txt
```

`requirements-dashboard.txt` is the dashboard set: Streamlit, pandas, NumPy, Plotly, and openpyxl. openpyxl is what reads an Excel `.xlsx` upload. The upload screen accepts CSV and `.xlsx`. Legacy `.xls` is not supported.

If `py -3.14` is not available, create the virtual environment with an installed Python that meets the project requirement, Python 3.14 or newer. The requirements file cannot install Python itself.

The Sample Superstore file is optional. When `data/processed/superstore_cleaned.csv` is present and valid, a new session loads it. When it is missing or invalid, the dashboard still starts, says that no substitute dataset was loaded, and offers **Upload retailer data**. The script does not require the CSV in order to start.

### Start from PowerShell

From the project root, this is the same application:

```powershell
.\.venv\Scripts\python.exe -m streamlit run dashboard/app.py
```

`streamlit` is not on the system PATH unless you activate the virtual environment first. After activation, this is the same command:

```powershell
streamlit run dashboard/app.py
```

### Troubleshooting

- **The virtual environment was not found.** Run the two setup commands above. Keep `Start_Superstore_Analytics.bat` in the project root. A copy of the script in another folder looks for `.venv` beside that copy.
- **requirements-dashboard.txt was not found.** Start the script from the project copy. The script does not install packages.
- **Streamlit is not available.** Run `.\.venv\Scripts\python.exe -m pip install -r requirements-dashboard.txt` in this project. The script will not install it for you.
- **Port 8501 is already in use.** The script leaves the other program running and does not start a second dashboard. Free port 8501 and double-click the script again, or choose another port yourself:

```powershell
.\.venv\Scripts\python.exe -m streamlit run dashboard/app.py --server.port 8502
```

  Then open <http://localhost:8502>.
- **The browser does not open.** Open <http://localhost:8501> from the startup window.
- **The page says the Sample Superstore dataset is not available.** The cleaned CSV is not in this folder. Use **Upload retailer data**, or place the file at `data/processed/superstore_cleaned.csv` and start again. The app does not load a different file in its place. CSV and `.xlsx` uploads are accepted. `.xls` is not.

## Tests

From the project root, after the development install:

```powershell
$env:PYTHONDONTWRITEBYTECODE = "1"
.\.venv\Scripts\python.exe -m pytest -p no:cacheprovider
```

Local validation on 10 December 2026, commit `dfe5aed`, reported **334 passed, 0 failed, and 1 skipped**. The skip is a PostgreSQL security test that runs only when a database URL is configured. That test belongs to separate, uncommitted identity work sitting in this working tree. A checkout of the release commit alone does not include those files, so its count can differ. Run the command above and read the result for the tree you have.

Upload tests cover the upload screen, column mapping, validation, and switching the session between the sample and a retailer file. The sidebar offers **Upload retailer data**. That screen is not one of the seven section routes.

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
- A retailer upload lasts only for the current browser session. It is not saved to disk. A new session loads Sample Superstore when that file is present. When it is not, the new session has no dataset until you publish an upload.
- There is no user account and no separate data store per person. Two people who share one Streamlit session see the same active dataset. Separate browser sessions do not. This is not multi-user or multi-tenant isolation.
- Excel `.xls` is not available. `.xlsx` needs `openpyxl` from `requirements-dashboard.txt`.

## Roadmap

Work that would extend this portfolio without turning it into a forecasting product:

- Recapture the five desktop sections that sit below the current frames, and add phone-width shots for the sections that do not have one.
- A short written case study that uses only the figures the dashboard already calculates.
- Clearer notes on partial years when a reader compares 2014 or 2017 with 2015 or 2016.

Authentication, a public API, and a hosted deployment are outside this release. Forecasting and machine learning are not planned for this application.

## License

Original project code is licensed under the MIT License. The terms are in [LICENSE](LICENSE). Copyright 2026 Tsegazeab.

The Sample Superstore dataset is not covered by that licence. It remains subject to the source’s own terms. The MIT licence does not grant the right to redistribute the dataset.
