# Superstore Analytics

![Portfolio](https://img.shields.io/badge/status-portfolio-0B5FFF)
![Python 3.14+](https://img.shields.io/badge/Python-3.14%2B-3776AB)
![Streamlit 1.68.0](https://img.shields.io/badge/Streamlit-1.68.0-FF4B4B)
![pandas 2.3.3](https://img.shields.io/badge/pandas-2.3.3-150458)
![Plotly 7.2.0](https://img.shields.io/badge/Plotly-7.2.0-3F4F75)
![License MIT](https://img.shields.io/badge/license-MIT-green)

**Portfolio project** for graduate Data Analyst, junior BI Analyst, and junior analytics-engineering roles in New Zealand and elsewhere.

A local retail **business-intelligence** dashboard that turns an order-line table into **descriptive, diagnostic, and explanatory** views — with shared date filters, explicit metric definitions, data validation, and automated tests.

It does **not** forecast demand, train a model, score future customers, or recommend a price. It does not sign a user in, and it does not publish the dashboard to a host.

| | |
| --- | --- |
| **What it does** | Validates a retail order-line table and opens seven interactive Streamlit / Plotly sections with KPI cards, charts, readings, and CSV downloads of the figures shown. |
| **Business problem** | Sales leaders are not always profit leaders; discounts sit beside losses without proving cause; ship-mode averages are often mistaken for delivery promises. |
| **Who benefits** | Analysts and BI practitioners who need a trustworthy descriptive dashboard pattern; hiring managers reviewing Python, data quality, and insight communication. |
| **Technologies** | Python 3.14+, pandas, Streamlit, Plotly, schema mapping, validation, pytest. |
| **Capabilities shown** | Cleaning/mapping/validation, reusable analytics modules, seven BI sections, session-only CSV/XLSX upload, methodology that refuses overclaiming. |

In-app title: **Retail Analytics**. Repository: **Superstore Analytics** (public `master` portfolio codebase).

**Navigate:** [Screenshots](#dashboard-screenshots) · [Quick start](#installation-and-quick-start) · [Synthetic demo](#synthetic-demonstration-dataset-instructions-path-a) · [Upload your own data](#upload-your-own-dataset) · [Documentation and case study](#documentation-and-case-study) · [Sample Superstore findings](#key-verified-business-findings)

---

## Dashboard screenshots

Photographs of the running local app (not mockups), captured on **16 December 2026** with the tracked synthetic demo uploaded for the session (`data/demo/synthetic_retail_demo.csv`, 750 fictional order lines). The sidebar shows **Retailer upload — synthetic_retail_demo.csv**. These frames demonstrate the live UI; they are **not** evidence for the Sample Superstore findings later in this README.

Desktop (1680 × 1300 CSS pixels), navigation order:

![Executive Overview — synthetic demo](docs/screenshots/01-overview.png)

![Sales Analytics — synthetic demo](docs/screenshots/02-sales.png)

![Product Analytics — synthetic demo](docs/screenshots/03-products.png)

![Customer Analytics — synthetic demo](docs/screenshots/04-customers.png)

![Regional Analytics — synthetic demo](docs/screenshots/05-regions.png)

![Discount Analytics — synthetic demo](docs/screenshots/06-discounts.png)

![Shipping Analytics — synthetic demo](docs/screenshots/07-shipping.png)

Phone width (390 × 844 CSS pixels):

![Mobile Executive Overview — synthetic demo](docs/screenshots/08-mobile-overview.png)

![Mobile navigation — synthetic demo](docs/screenshots/09-mobile-navigation.png)

Capture settings and regeneration notes: [docs/screenshots/capture-checklist.md](docs/screenshots/capture-checklist.md).

---

## Installation and quick start

Python **3.14 or newer** must already be installed. That floor matches the environment used for the historical `v1.1.0-rc1` validation. Widening support is a later change if approved.

### Windows (PowerShell)

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dashboard.txt
.\.venv\Scripts\python.exe -m streamlit run dashboard/app.py
```

Or double-click `Start_Superstore_Analytics.bat`. Open <http://localhost:8501>.

### macOS / Linux

```bash
python3.14 -m venv .venv
.venv/bin/python -m pip install -r requirements-dashboard.txt
.venv/bin/python -m streamlit run dashboard/app.py
```

### Troubleshooting

- **Port 8501 in use** — free it, or run with `--server.port 8502`.
- **No dataset** — upload the synthetic demo (Path A) or your own compatible CSV/XLSX. The app does not download Sample Superstore automatically.

---

## Synthetic demonstration dataset instructions (Path A)

Use this path to explore all seven sections **without** the Sample Superstore file.

1. Clone this repository and install dependencies ([quick start](#installation-and-quick-start)).
2. Launch the app.
3. Click **Upload retailer data**.
4. Choose [`data/demo/synthetic_retail_demo.csv`](data/demo/synthetic_retail_demo.csv) (750 fictional order lines).
5. Continue through Map → Validate → Preview → **Publish for the next phase**.
6. Open Overview, Sales, Products, Customers, Regions, Discounts, and Shipping.

Regenerate with the fixed seed if needed:

```powershell
.\.venv\Scripts\python.exe data/demo/generate_synthetic_retail_demo.py
```

Details: [data/demo/README.md](data/demo/README.md).

**Important:** This file is independently authored synthetic data. It does **not** contain Sample Superstore records and does **not** reproduce the published Sample Superstore findings below.

---

## Upload your own dataset

**Upload retailer data** opens a five-step flow: Upload → Map → Validate → Preview → Confirm.

- Accepts CSV and Excel `.xlsx` (openpyxl). Legacy `.xls` is not supported.
- Suggests canonical fields from header aliases; does not guess near misses; blocks ambiguous dates until a format is chosen.
- Quality findings are errors (block), warnings (require acceptance), or informational notices.
- The file stays in **session memory** only. It does not overwrite sample files on disk.

| Section | What it shows |
| --- | --- |
| Overview | Sales, profit, margin, orders, average order value, average discount, trends, category and region comparisons. |
| Sales | Movement by day, month, quarter, or year, with period growth. Order count labelled Unique Orders. |
| Products | Category, subcategory, and product sales, profit, margin, losses, and sales concentration. |
| Customers | Identified customers, repeat purchase, and RFM segments on the selected dates. |
| Regions | Country, region, state, and city totals from recorded place text. |
| Discounts | Recorded discount rates and bands with profit observed in each band (not causal). |
| Shipping | Ship mode and order-to-shipment duration in calendar days. |

Each section has KPI cards, a short reading, Plotly charts, and a CSV download. Empty date ranges keep filters and hide charts that would otherwise show misleading zeros.

Detail: [docs/RETAILER_UPLOAD.md](docs/RETAILER_UPLOAD.md).

---

## Documentation and case study

| Document | Contents |
| --- | --- |
| [docs/CASE_STUDY.md](docs/CASE_STUDY.md) | Business analytics case study (Sample Superstore evidence) |
| [docs/KEY_FINDINGS.md](docs/KEY_FINDINGS.md) | Full Sample Superstore findings |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Application structure |
| [docs/DATA_AND_METHODOLOGY.md](docs/DATA_AND_METHODOLOGY.md) | Cleaning and metrics |
| [docs/RETAILER_UPLOAD.md](docs/RETAILER_UPLOAD.md) | Upload workflow |
| [data/demo/README.md](data/demo/README.md) | Synthetic demo dataset |
| [docs/screenshots/capture-checklist.md](docs/screenshots/capture-checklist.md) | Screenshot settings |
| [LICENSE](LICENSE) | MIT licence for original project code |

For the full narrative of the business problem, methodology, findings, and recommendations (Sample Superstore evidence only; synthetic demo kept separate), start with **[docs/CASE_STUDY.md](docs/CASE_STUDY.md)**.

---

## Project purpose and business problem

Retail managers often see a category lead sales while profit tells a weaker story, a discount sitting next to a loss without proof of cause, or a ship-mode average read as a delivery promise when the data only records order-to-shipment wait. This project keeps those distinctions visible on every page: shared dates, paired margin rules, observational discount bands, and shipping duration defined narrowly.

---

## Key verified business findings

Figures below are from the **historical Sample Superstore teaching extract** on **3 January 2014 – 30 December 2017**. They were recomputed from a local cleaned copy of that extract (not shipped in git). They are **not** from the synthetic demo file. They are descriptive only — not forecasts or causal claims.

Full write-up: [docs/KEY_FINDINGS.md](docs/KEY_FINDINGS.md). Definitions: [docs/DATA_AND_METHODOLOGY.md](docs/DATA_AND_METHODOLOGY.md). Case study: [docs/CASE_STUDY.md](docs/CASE_STUDY.md).

### Sales performance and profitability

1. **Observation.** 9,994 order lines · 5,009 orders · sales $2,297,200.86 · profit $286,397.02 · margin 12.5% (~12.47% before display rounding) · average order value $458.61 · missing profit 0 lines on this cleaned file.
2. **Business interpretation.** Establishes the size of the book and recorded profitability before drilling into products, places, or discounts.
3. **Management question.** Which date ranges or categories move margin away from this full-range baseline?

### Product performance

1. **Observation.** Technology leads category sales ($836,154.03) and category profit ($145,454.95). Bookcases, Supplies, and Tables have negative total profit. 1,862 distinct products; 301 loss-making; 32 product ids with conflicting names.
2. **Business interpretation.** Sales leadership and profit leadership can diverge; loss lists and name conflicts are review points.
3. **Management question.** Which products drive the largest absolute profit deficit inside those weak subcategories?

### Customer performance

1. **Observation.** 793 identified customers; 781 (98.5%) have more than one order. The highest-sales customer is not the highest-profit customer. RFM labels are historical heuristics, not predictions.
2. **Business interpretation.** Repeat behaviour and the sales-versus-profit split show why contribution should be read with revenue rankings.
3. **Management question.** Within one RFM segment, who still leads sales while trailing on profit?

### Regional performance

1. **Observation.** United States / West has the highest regional sales at $725,457.82. Places are recorded text, not geocoded.
2. **Business interpretation.** Frames where a territory review might start while keeping geography honest as labels.
3. **Management question.** Inside that region, which states or cities combine high sales with weak margins?

### Discounts (observational)

1. **Observation.** Average recorded discount 0.156203 (~15.62% as a rate); median 0.2; 5,196 lines (52.0%) discounted across 2,954 orders. Band tables show profit **observed** with those rates — not proof that discount caused profit.
2. **Business interpretation.** Discount is common; the page separates coincidence from cause.
3. **Management question.** In a chosen category and region, which bands coincide with negative profit, and what else differs on those lines?

### Shipping

1. **Observation.** Average order-to-ship duration 3.96 calendar days; median 4; same-day 5.0% of 5,009 orders. “Within threshold” defaults to ≤2 days and is not an on-time delivery flag.
2. **Business interpretation.** Prevents reading ship-mode averages as customer delivery promises.
3. **Management question.** For each ship mode, what share of orders falls within two days by region?

---

## Technology stack

| Layer | Choice |
| --- | --- |
| Language | Python **3.14 or newer** (RC1 validated on 3.14.1) |
| Interface | Streamlit 1.68.0 |
| Tables | pandas 2.3.3, NumPy 2.5.5 |
| Charts | Plotly 7.2.0 |
| Excel uploads | openpyxl 3.1.5 |
| Tests | pytest 8+ |

Install the dashboard from `requirements-dashboard.txt`. `pyproject.toml` / `requirements.txt` also list libraries used by retained local tooling; the public portfolio entry point `dashboard/app.py` does not import them.

---

## Architecture and data workflow

```text
CSV / XLSX (sample path, synthetic demo upload, or retailer upload)
        │
        ▼
schema map + validation  →  session active dataset
        │
        ▼
dashboard/pages/  →  *_data builders  →  src/analytics/  →  KPI / Plotly / CSV
```

- `src/analytics/` calculates measures and does not import Streamlit or Plotly.
- SQLite under `data/superstore.db` is an **optional preparation** path for Sample Superstore cleaning scripts. The running public dashboard does **not** query SQLite.

Detail: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

---

## Original dataset attribution and access (Path B)

The portfolio **findings** were developed using the **Sample Superstore** teaching extract (9,994 order lines). Current README screenshots use the synthetic demo so visitors can match the public repository without that CSV.

- That CSV is **not** redistributed in this repository. Redistribution rights have not been established for bundling it with the code.
- Obtain a copy yourself from Tableau’s official sample-data resources, subject to applicable terms:
  [https://public.tableau.com/app/resources/sample-data](https://public.tableau.com/app/resources/sample-data)
- Prepare or place a cleaned table at `data/processed/superstore_cleaned.csv` if you want it to load on a new session, **or** upload a compatible file through **Upload retailer data**.
- Preparation and metric rules: [docs/DATA_AND_METHODOLOGY.md](docs/DATA_AND_METHODOLOGY.md).

Do not commit Sample Superstore CSV or SQLite files. Both patterns are gitignored under `data/` (except the tracked synthetic demo assets).

---

## Testing and quality assurance

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
$env:PYTHONDONTWRITEBYTECODE = "1"
.\.venv\Scripts\python.exe -m pytest -p no:cacheprovider
```

```bash
.venv/bin/python -m pip install -e ".[dev]"
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -p no:cacheprovider
```

The tracked suite covers analytics modules, the seven pages, shared filters, empty states, upload/mapping/validation, and the synthetic demo file. Run the command on your checkout and use that result.

---

## Metric definitions and analytical methodology

- Order-line grain; orders counted as distinct `order_id` values.
- Inclusive shared order-date filter on all seven sections.
- Paired profit margin: a line enters margin only when both sales and profit are recorded and finite.
- Customer RFM is a historical heuristic on the selected orders — not a prediction.
- Discount bands describe recorded rates — not a causal model.
- Shipping duration is calendar days from order date to ship date — not delivery time.

Full definitions: [docs/DATA_AND_METHODOLOGY.md](docs/DATA_AND_METHODOLOGY.md).

---

## Limitations

- Sample Superstore is a fictitious teaching extract and is not licensed for redistribution with this code.
- 2014 begins 3 January and 2017 ends 30 December — not full calendar years.
- Profit is the recorded column; the app does not calculate it from cost.
- Discount figures are observational, not causal.
- RFM labels are heuristics for the selected dates, not a propensity model.
- Shipping duration is not transit time to the customer.
- Geography is line text, not geocoded.
- Retailer uploads last for the browser session only.
- There is no login, hosted database, or public deployment in this portfolio release.
- Excel `.xls` is not supported.

---

## Version note

| Artefact | Value |
| --- | --- |
| Public `master` tip | Portfolio commit `0b02717` (`feat: prepare Superstore Analytics portfolio release`) |
| Historical Git tag | `v1.1.0-rc1` remains on earlier commit `6d3cdce…` — **not** retargeted to current `master` |
| `pyproject.toml` version | `1.1.0rc1` (unchanged in this presentation pass; PEP 440 form of the historical RC) |
| Earlier tag | `v1.0.0` remains historical |
| Stable release | **None claimed** for the current portfolio tip — no new tag or GitHub Release in this phase |
| Python | `>=3.14` unchanged (matches RC1 validation evidence) |

The README status badge is **portfolio**, not a release badge, so it does not imply that tag `v1.1.0-rc1` equals the latest `master` commit. Tags and history are not rewritten. A future authorised release should keep tag, badge, and package version aligned.

### Suggested GitHub repository description (manual About update)

> Descriptive and diagnostic retail BI dashboard in Python (Streamlit, pandas, Plotly): seven analytics sections, validation, and pytest. Portfolio project — no forecasting.

### Suggested GitHub topics (manual About update)

- Keep: `business-intelligence`, `data-analytics`, `data-visualization`, `pandas`, `plotly`, `python`, `retail-analytics`, `streamlit`
- Remove: `sqlite`
- Add: `data-analysis`, `dashboard`

Update these in the GitHub repository **About** settings manually if desired. This task does **not** change GitHub settings.

---

## License

Original project code is licensed under the MIT License. See [LICENSE](LICENSE). Copyright 2026 Tsegazeab.

The Sample Superstore dataset is not covered by that licence. The fictional files under `data/demo/` are part of this project and may be used with the code under MIT.
