# Screenshot capture checklist

This folder holds photographs of the running Streamlit dashboard. Do not replace them with mockups, cropped KPI graphics, or generated images. Recapture a file only from the live app, then save it under the same name.

## Current capture record

| Field | Value |
| --- | --- |
| Capture date | **16 December 2026** |
| Application version | **`v1.1.0-rc1`** (commit `6d3cdce…`) with Phase 2 working-tree presentation updates |
| Dataset | **`data/demo/synthetic_retail_demo.csv`** (750 fictional lines), published in-session via **Upload retailer data** |
| Dataset label in UI | Active dataset: Retailer upload — `synthetic_retail_demo.csv` |
| Desktop viewport | **1680 × 1300** CSS pixels, zoom 100%, light theme, sidebar expanded |
| Mobile viewport | **390 × 844** CSS pixels, device scale factor 2, light theme |
| Automation helper | `docs/screenshots/capture_synthetic_screenshots.py` (Chrome DevTools; requires Streamlit running) |

These screenshots demonstrate the public UI with the redistributable synthetic demo. They must **not** be cited as Sample Superstore findings. Sample Superstore headline figures remain in the README Key findings section and in [docs/KEY_FINDINGS.md](../KEY_FINDINGS.md).

## Files in this folder

| File | Page | Last refreshed |
| --- | --- | --- |
| `01-overview.png` | Overview — KPIs, readings, top of sales/profit trends | 16 December 2026 (synthetic) |
| `02-sales.png` | Sales — KPIs and readings | 16 December 2026 (synthetic) |
| `03-products.png` | Products — KPIs and readings | 16 December 2026 (synthetic) |
| `04-customers.png` | Customers — KPIs and notes | 16 December 2026 (synthetic) |
| `05-regions.png` | Regions | 16 December 2026 (synthetic) |
| `06-discounts.png` | Discounts | 16 December 2026 (synthetic) |
| `07-shipping.png` | Shipping — duration KPIs (not delivery time) | 16 December 2026 (synthetic) |
| `08-mobile-overview.png` | Overview at phone width, sidebar collapsed | 16 December 2026 (synthetic) |
| `09-mobile-navigation.png` | Phone width, sidebar open showing the seven sections | 16 December 2026 (synthetic) |

All nine files above were refreshed on 16 December 2026. No screenshot in this set still requires manual capture for Phase 3.1.

Optional phone frames for other sections (`10-sales-mobile.png` …) are **not** in the folder and are **not** linked from the README.

## How to recapture (synthetic demo)

1. From the project root, start the app (example port 8502):

```powershell
.\.venv\Scripts\python.exe -m streamlit run dashboard/app.py --server.port 8502 --server.headless true
```

2. Either run the helper (Google Chrome required):

```powershell
.\.venv\Scripts\python.exe docs/screenshots/capture_synthetic_screenshots.py
```

Or capture manually:

1. Open the app URL in a private window at **1680 × 1300**.
2. Click **Upload retailer data** → choose `data/demo/synthetic_retail_demo.csv` → Map → Validate → Preview → **Publish for the next phase**.
3. Confirm the sidebar shows **Retailer upload — synthetic_retail_demo.csv** and **750** rows.
4. Click **Reset to full date range** if needed (demo span is 4 January 2024 – 28 June 2025).
5. For each section in order Overview → Shipping, wait for charts, move the pointer off Plotly toolbars, save over `01`–`07`.
6. For mobile: 390 × 844, capture Overview with sidebar closed (`08`), then open the sidebar for the seven-section list (`09`).

## Controls for a consistent synthetic session

| Control | Default after publishing the demo |
| --- | --- |
| Order dates | Full demo span (4 Jan 2024 – 28 Jun 2025) |
| Overview / Sales trend | Monthly |
| Sales growth comparison | Month-over-month |
| Products to show | 10 |
| Sales concentration threshold | 80 |
| Customers to show | 10 |
| Customer segment | All segments |
| Geographic level | Region |
| Shipping duration threshold | 2 calendar days |

Synthetic headline figures on that full span (for visual QA only): sales **$259,148.26**, profit **$14,756.48**, margin **5.7%**, orders **416**, lines **750**.

## Sample Superstore captures (optional, not in README currently)

If you ever recapture against a local cleaned Sample Superstore file for internal QA, use viewport **1680 × 1050**, dates **2014/01/03 – 2017/12/30**, and do **not** overwrite the public synthetic PNGs without updating the README captions. That teaching extract is not redistributed in git.

## Before you keep a file

- Sidebar dataset label matches the story you will tell in the README.
- No Streamlit exception and no browser chrome/devtools in the frame.
- Plotly toolbar is not covering a bar.
- You did not edit numbers in the image.
- The sidebar lists only the seven sections.
