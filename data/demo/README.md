# Synthetic demonstration dataset

Files in this folder are **fictional**. They exist so a recruiter can exercise the Streamlit app without obtaining the Sample Superstore teaching extract.

| File | Role |
| --- | --- |
| `synthetic_retail_demo.csv` | 750 artificial order lines (seed `20261216`) |
| `generate_synthetic_retail_demo.py` | Regenerates the CSV from independent rules |

## Independence

- Customer names, product names, order ids, places, and amounts are invented for this project.
- The generator does **not** read `data/raw/`, `data/processed/superstore_cleaned.csv`, or any Sample Superstore file.
- The CSV is **not** a sample, transform, or redistribution of Sample Superstore.
- Public portfolio screenshots show the application running with this synthetic demonstration dataset. They illustrate layout, navigation, and functionality only. They are **not** evidence of the historical Sample Superstore analytical findings.
- Historical findings are documented separately in [docs/CASE_STUDY.md](../../docs/CASE_STUDY.md) and [docs/KEY_FINDINGS.md](../../docs/KEY_FINDINGS.md).

## Regenerate

From the project root:

```powershell
.\.venv\Scripts\python.exe data/demo/generate_synthetic_retail_demo.py
```

```bash
.venv/bin/python data/demo/generate_synthetic_retail_demo.py
```

The same seed always rewrites the same bytes.

## How to use in the app

Prefer **Upload retailer data** → choose `data/demo/synthetic_retail_demo.csv` → Map → Validate → Preview → **Publish for the next phase**.

See the README section “Synthetic demonstration dataset instructions” for full Path A steps.
