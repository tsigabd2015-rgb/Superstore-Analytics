# Key findings (Sample Superstore teaching extract)

These observations come from the **historical Sample Superstore** teaching extract as loaded by this project on the full recorded order-date range **3 January 2014 through 30 December 2017**. They are descriptive results from a fictitious retail table.

They are **not** results from `data/demo/synthetic_retail_demo.csv`, and they are **not** forecasts, causal claims, or advice for a live retailer.

**Evidence.** Figures were recomputed from the local cleaned table `data/processed/superstore_cleaned.csv` (gitignored) via `dashboard.canonical_loader.load_canonical_dataset` on 16 December 2026, and they match [DATA_AND_METHODOLOGY.md](DATA_AND_METHODOLOGY.md). The original CSV is not redistributed in this repository.

**Screenshots.** Public portfolio screenshots use the independent synthetic demonstration dataset (`data/demo/synthetic_retail_demo.csv`). They illustrate the application interface only. They are **not** evidence for the Sample Superstore findings in this document. See also [CASE_STUDY.md](CASE_STUDY.md).

## 1. Sales performance and profitability

1. **Observation.** On the full range the extract records **9,994** order lines, **5,009** distinct orders, sales **$2,297,200.86**, profit **$286,397.02**, displayed profit margin **12.5%** (about **12.47%** before one-decimal display), and average order value **$458.61**. Missing profit on this cleaned file is **0** lines.
2. **Business interpretation.** Gives a single baseline for book size and recorded profitability before slicing by product, place, or discount.
3. **Management question.** Which date ranges or categories move margin away from this full-range baseline?

## 2. Product performance

1. **Observation.** **Technology** leads category sales at **$836,154.03** and category profit at **$145,454.95**. **Bookcases**, **Supplies**, and **Tables** have **negative total profit**. There are **1,862** distinct products and **301** loss-making products. **32** product ids have more than one product name; conflicting names are left unresolved.
2. **Business interpretation.** Sales leadership and profit leadership can diverge; loss lists and name conflicts are assortment and data-quality review points.
3. **Management question.** Which products drive the largest absolute profit deficit inside those weak subcategories?

## 3. Customer performance

1. **Observation.** **793** identified customers; **781** (**98.5%**) have more than one order. The customer with the highest sales is **not** the customer with the highest profit. Names are dataset labels, not identified people. RFM labels on the page are historical heuristics for the selected dates, not predictions.
2. **Business interpretation.** Repeat behaviour and the sales-versus-profit split show why contribution should be read with revenue rankings.
3. **Management question.** Within one RFM segment, who still leads sales while trailing on profit contribution?

## 4. Regional performance

1. **Observation.** **United States / West** has the highest regional sales at **$725,457.82**. Place names are recorded text; they are not geocoded.
2. **Business interpretation.** Frames where a territory review might start while keeping geography honest as labels.
3. **Management question.** Inside that region, which states or cities combine high sales with weak margins?

## 5. Discounts (observational)

1. **Observation.** Average recorded discount **0.156203** (~**15.62%** when read as a rate); median **0.2**; **5,196** lines (**52.0%**) discounted across **2,954** orders; **4,798** zero-discount lines; none missing or invalid in this file. Band tables show profit **observed** with those rates.
2. **Business interpretation.** Discount is common here. The page separates “what was recorded beside a loss” from “what caused a loss” — association is not cause.
3. **Management question.** In a chosen category and region, which bands coincide with negative profit, and what else differs on those lines?

## 6. Shipping

1. **Observation.** Duration is ship date minus order date in calendar days (order-to-shipment wait, **not** delivery time). All **5,009** orders have one valid duration. Average **3.96** days; median **4**; same-day **5.0%**. Default “within threshold” is **≤2** days and is not an on-time delivery flag.
2. **Business interpretation.** Prevents reading ship-mode averages as customer delivery promises.
3. **Management question.** For each ship mode, what share of orders falls within two days by region?

## Interpretation limits

- Association is not cause.
- 2014 and 2017 are partial calendar years in this extract.
- Small groups can appear in loss lists; explanatory comparisons wait for larger groups.
- Nothing here estimates a future order, a future margin, or the effect of changing a discount.

See also [DATA_AND_METHODOLOGY.md](DATA_AND_METHODOLOGY.md).
