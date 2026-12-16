# Superstore Analytics — Business Analytics Case Study

**Portfolio case study** for graduate Data Analyst and Business Intelligence Analyst roles.
**Release:** Superstore Analytics `v1.1.0-rc1`
**Analytical source:** Historical Sample Superstore teaching extract (order dates **3 January 2014 – 30 December 2017**)
**Evidence:** Recomputed from the local cleaned table on 16 December 2026; aligned with [KEY_FINDINGS.md](KEY_FINDINGS.md) and [DATA_AND_METHODOLOGY.md](DATA_AND_METHODOLOGY.md)

> **Dataset boundary.** All business findings below come from the **Sample Superstore** teaching extract. The tracked file `data/demo/synthetic_retail_demo.csv` is a separate fictional demonstration dataset used only to exercise the application. Dashboard screenshots in this document show the live UI with that synthetic demo uploaded; they are **not** evidence for the Sample Superstore figures.

---

## 1. Executive summary

This case study examines a fictitious United States retail order-line table to show how a business analyst turns raw transactional data into clear, decision-ready views of sales, profit, products, customers, regions, discounts, and shipping.

On the full recorded date range the extract contains **9,994** order lines across **5,009** orders, with recorded sales of **$2,297,200.86** and recorded profit of **$286,397.02** (displayed margin **12.5%**, about **12.47%** before one-decimal display). Average order value is **$458.61**.

The analysis highlights patterns that matter to managers:

- **Sales leadership and profit leadership diverge.** Technology leads both category sales and category profit, yet Bookcases, Supplies, and Tables record **negative total profit**.
- **Customer revenue rankings are not the same as contribution.** Among **793** identified customers, **98.5%** place more than one order, and the highest-sales customer is not the highest-profit customer.
- **Discount and loss often appear together, without proving cause.** About **52%** of lines carry a positive recorded discount; higher discount bands coincide with weaker observed profit, which invites investigation rather than a causal conclusion.
- **Shipping measures order-to-shipment wait, not delivery.** Average duration is **3.96** calendar days (median **4**); this must not be read as transit time to the customer.

The accompanying Streamlit dashboard operationalises these distinctions with shared date filters, explicit metric definitions, validation, and seven interactive sections. The work is descriptive and diagnostic: it does not forecast demand, score future customers, or prescribe prices.

---

## 2. Business problem

Retail reporting often collapses several different questions into a single chart:

1. **Revenue versus contribution.** Categories and customers that lead sales may not lead profit. Ranking by sales alone can hide assortment or account issues.
2. **Discount beside loss.** A discount rate sitting next to a negative profit line is easy to treat as proof that the discount caused the loss. Without a controlled comparison, that reading overclaims the data.
3. **Ship-mode averages mistaken for delivery promises.** Many datasets record when an order shipped, not when it arrived. Treating order-to-ship days as on-time delivery misleads operations and customer-service reviews.
4. **Inconsistent definitions.** Order counts, margins, and averages change meaning if one analyst counts lines as orders, fills missing profit with zero, or mixes full and partial calendar years.

This project addresses those problems by fixing definitions first, then presenting paired sales-and-profit views, observational discount bands, and a narrowly defined shipping duration — so a manager can see what the table supports and what it does not.

---

## 3. Project objectives

| Objective | How it is met |
| --- | --- |
| Establish a trustworthy baseline for the book | Full-range sales, profit, margin, orders, and average order value with documented formulas |
| Separate sales performance from profitability | Category, subcategory, product, customer, and region tables always show sales and profit together where both exist |
| Support diagnostic follow-up without overclaiming | Short readings state observations, business meaning, and management questions — not causal claims |
| Make metric rules reusable and testable | Shared `src/analytics/` modules, methodology documentation, and automated tests |
| Demonstrate a usable BI product | Seven Streamlit sections with filters, KPI cards, charts, and CSV downloads of the figures shown |

Out of scope for this portfolio release: forecasting, machine learning, price optimisation, hosted multi-user deployment, and redistribution of the Sample Superstore CSV.

---

## 4. Dataset and source

### Analytical dataset (findings)

| Attribute | Value |
| --- | --- |
| Source | Sample Superstore teaching extract (fictitious retail table) |
| Grain | One row = one **order line** (not necessarily one whole order) |
| Size | 9,994 lines · 21 original columns · Latin-1 encoding |
| Order dates | 3 January 2014 through 30 December 2017 |
| Orders | 5,009 distinct `Order ID` values |
| Customers | 793 distinct `Customer ID` values |
| Redistribution | Original CSV is **not** shipped in this repository |

The teaching file is obtained separately (for example from Tableau’s sample-data resources). Preparation rules and column meanings are recorded in [DATA_AND_METHODOLOGY.md](DATA_AND_METHODOLOGY.md).

### Demonstration dataset (application only)

| Attribute | Value |
| --- | --- |
| File | [`data/demo/synthetic_retail_demo.csv`](../data/demo/synthetic_retail_demo.csv) |
| Size | 750 fictional order lines (seed `20261216`) |
| Purpose | Let a recruiter run all seven sections without Sample Superstore |
| Independence | Generated independently; not a sample or transform of Sample Superstore |

**Do not treat synthetic demo totals as Sample Superstore findings.**

### Screenshot note

The images below are genuine captures of the running app with the synthetic demo active. They illustrate layout and navigation only.

![Executive Overview — synthetic demo UI](screenshots/01-overview.png)

![Sales Analytics — synthetic demo UI](screenshots/02-sales.png)

---

## 5. Data preparation and quality assurance

Preparation for the Sample Superstore path is separate from retailer session upload.

**Cleaning (Sample Superstore scripts).** The cleaner reads the local SQLite raw table, parses order and ship dates (month/day/year for that extract), restores confirmed northeastern postal-code leading zeros, trims product-name edges, and **does not** delete rows, impute profit, or drop loss-making lines. Row ID is dropped from the cleaned analysis table. Conflicting product ids (**32** ids with more than one name) are left unresolved and flagged for review.

**Validation before analysis.** At dashboard startup the cleaned CSV is mapped through the canonical schema. `order_date` and `sales` are required. Non-finite sales and profit become missing on an analytics copy; zeros stay zero; rows are not deleted. Missing profit on this cleaned file is **0** lines.

**Retailer / demo upload.** Uploaded CSV or `.xlsx` files stay in browser session memory: Map → Validate → Preview → Confirm. Errors block publication; warnings require explicit acceptance. Negative recorded profit is kept. Cost is never used to invent profit. See [RETAILER_UPLOAD.md](RETAILER_UPLOAD.md).

**Quality posture.** The project prefers an honest gap (“profit not recorded”) over a silent zero. Empty date selections keep filters and hide charts that would otherwise show misleading zeros.

---

## 6. Analytical methodology

Key definitions used throughout (full detail in [DATA_AND_METHODOLOGY.md](DATA_AND_METHODOLOGY.md)):

| Term | Definition used here |
| --- | --- |
| **Sales (revenue)** | Sum of finite line `sales`. Recorded; not derived from quantity × price in this project |
| **Profit** | Sum of finite line `profit`. Recorded; not calculated from cost |
| **Orders** | Count of distinct non-missing `order_id` values (not line counts) |
| **Order lines** | Row count of the filtered table |
| **Average order value** | Sales on lines with an order id ÷ distinct order ids (**$458.61** on the full cleaned file) |
| **Profit margin** | Paired lines only: both sales and profit finite; ratio shown as one-decimal percent (**12.5%** here) |
| **Discount** | Recorded line rate, not rescaled (0.15 stays 0.15) |
| **Shipping duration** | Ship date − order date in **calendar days** (order-to-shipment wait). **Not** delivery duration |
| **RFM segments** | Historical heuristics on the selected dates; not predictions |

**Interpretation rules.** Association is not causation. Partial years (2014 starts 3 January; 2017 ends 30 December) are not treated as full calendar years. Small groups may appear in loss lists; explanatory comparisons wait for larger groups. Geography is recorded place text, not geocoding.

---

## 7. Sales performance

**What the data shows.** Over the full recorded range, the book records sales of **$2,297,200.86** across **5,009** orders and **9,994** lines. Average order value is **$458.61**.

Year-level recorded sales (from the project EDA report; 2014 and 2017 are partial calendar years):

| Year | Sales | Orders | Calendar completeness |
| --- | ---: | ---: | --- |
| 2014 | $484,247.50 | 969 | Partial |
| 2015 | $470,532.51 | 1,038 | Complete |
| 2016 | $609,205.60 | 1,315 | Complete |
| 2017 | $733,215.26 | 1,687 | Partial |

Average monthly sales in the EDA peak in November (**$88,115.27**) and are lowest in February (**$14,937.81**). Year-over-year percentages that compare a partial year with a complete year should be read cautiously.

**Why it matters.** A single, definition-stable sales baseline lets managers ask whether a later slice (category, region, or discount band) is unusually strong or weak relative to the whole book — without confusing line counts with orders.

**What a manager could investigate.** Which complete years or months move volume relative to this baseline, and do those same periods also move margin (section 8)?

---

## 8. Profitability analysis

**What the data shows.** Recorded profit is **$286,397.02**. Displayed aggregate margin is **12.5%** (about **12.47%** before rounding). Because this cleaned file has no missing profit, paired margin equals total profit ÷ total sales.

Category profit is uneven:

| Category | Sales | Profit | Margin (approx.) |
| --- | ---: | ---: | ---: |
| Technology | $836,154.03 | $145,454.95 | 17.4% |
| Office Supplies | $719,047.03 | $122,490.80 | 17.0% |
| Furniture | $741,999.80 | $18,451.27 | 2.5% |

Furniture records substantial sales with far thinner contribution than Technology or Office Supplies. Negative-profit **lines** number **1,871** of 9,994 (**18.7%**) in the EDA; those lines remain in the table rather than being filtered out.

**Why it matters.** Sales growth that concentrates in thin-margin or loss-prone groups can expand revenue while weakening the book’s recorded contribution. Managers who only watch sales can miss that.

**What a manager could investigate.** Inside Furniture, which subcategories and products drive the profit gap (section 9)? On short date ranges, does profit contribution become unavailable because total profit is zero or negative — and what that implies for ranking charts?

---

## 9. Product performance

**What the data shows.**

- **Technology** leads category sales (**$836,154.03**) and category profit (**$145,454.95**).
- Subcategories with **negative total profit:** Bookcases (**−$3,472.56**), Supplies (**−$1,189.10**), and Tables (**−$17,725.48**).
- **1,862** distinct product ids; **301** loss-making products (total profit below zero).
- **32** product ids have more than one product name — a data-quality issue left unresolved in cleaning.

EDA also shows high-margin pockets (for example Paper and Labels at the subcategory level) alongside large absolute losses on specific product names (for example certain tables and machines). Those product-level ranks use cleaned product names; conflicting ids mean a name is not treated as a guaranteed unique catalog key.

![Product Analytics — synthetic demo UI](screenshots/03-products.png)

**Why it matters.** Assortment decisions need both volume and contribution. A subcategory can generate meaningful sales while destroying recorded profit. Unresolved name conflicts undermine trust in product-level rankings until catalog hygiene improves.

**What a manager could investigate.** Which individual products drive the largest absolute profit deficit inside Tables, Bookcases, and Supplies? Are loss-making names concentrated in specific regions or discount bands (without treating that overlap as proof of cause)?

---

## 10. Customer analysis

**What the data shows.**

- **793** identified customers; **781** (**98.5%**) have more than one order on the full range.
- Attributed sales match the book total (**$2,297,200.86**) when customers are complete on this file.
- The customer with the highest sales is **not** the customer with the highest profit (KEY_FINDINGS). EDA illustrates the pattern: for example, the top sales customer (`SM-20320`) records high sales with **negative** profit, while other high-sales customers contribute strongly positive profit.
- Market segments (Consumer, Corporate, Home Office) differ in scale and margin; Consumer leads sales at **$1,161,401.35** with about **11.5%** margin in the EDA. RFM labels on the dashboard are separate historical heuristics, not forecasts.

![Customer Analytics — synthetic demo UI](screenshots/04-customers.png)

**Why it matters.** Repeat behaviour shows the book is largely multi-order customers in this teaching extract. Ranking accounts by sales alone can elevate unprofitable relationships. RFM is useful for **describing** who bought how recently and how often inside the selected window — not for predicting who will buy next.

**What a manager could investigate.** Within one RFM segment, who still leads sales while trailing on profit contribution? Which accounts combine high average order value with negative recorded profit?

---

## 11. Regional performance

**What the data shows.** Place fields are recorded text (not geocoded). Regional sales on the full range:

| Region | Sales | Profit | Margin (approx.) |
| --- | ---: | ---: | ---: |
| West | $725,457.82 | $108,418.45 | 14.9% |
| East | $678,781.24 | $91,522.78 | 13.5% |
| Central | $501,239.89 | $39,706.36 | 7.9% |
| South | $391,721.91 | $46,749.43 | 11.9% |

**United States / West** has the highest regional sales (**$725,457.82**). EDA state and city tables show that high sales and high profit do not always travel together (for example, some high-sales cities record negative total profit).

![Regional Analytics — synthetic demo UI](screenshots/05-regions.png)

**Why it matters.** Territory reviews should start with volume and contribution together. Central’s thinner margin relative to West and East is a prompt for state- and city-level drill-down, not an automatic conclusion about regional management quality.

**What a manager could investigate.** Inside West or Central, which states or cities combine high sales with weak or negative margins? Do loss-making cities overlap with specific product or discount concentrations?

---

## 12. Discount analysis

**What the data shows.** Discount is common and must be read observationally:

- Average recorded discount **0.156203** (~**15.62%** when read as a rate); median **0.2**
- **5,196** lines (**52.0%**) discounted across **2,954** orders; **4,798** zero-discount lines
- None missing or invalid on this cleaned file

EDA band totals (profit **observed** with those rates — not proof of cause):

| Band | Lines | Sales | Profit | Margin (approx.) |
| --- | ---: | ---: | ---: | ---: |
| No Discount | 4,798 | $1,087,908.47 | $320,987.60 | 29.5% |
| Low (≤0.20) | 3,803 | $846,522.24 | $100,875.47 | 11.9% |
| Moderate | 460 | $234,137.90 | −$35,817.47 | −15.3% |
| High | 215 | $71,048.21 | −$28,944.19 | −40.7% |
| Very High | 718 | $57,584.04 | −$70,614.40 | −122.6% |

Pearson correlations in the EDA (discount vs profit **−0.219**; discount vs line margin **−0.864**) describe association only.

![Discount Analytics — synthetic demo UI](screenshots/06-discounts.png)

**Why it matters.** Managers often need a honest band view: higher recorded discounts **coincide** with weaker observed profit in this table. That supports prioritising which categories and regions to review — it does **not** by itself prove that lowering a rate would raise profit by a known amount.

**What a manager could investigate.** In a chosen category and region, which bands coincide with negative profit, and what else differs on those lines (product mix, quantity, ship mode)?

---

## 13. Shipping analysis

**What the data shows.** Duration is **ship date minus order date** in calendar days — the wait from order to shipment. It is **not** customer delivery time, and “within threshold” (default **≤2** days) is **not** an on-time delivery flag.

- All **5,009** orders have one valid duration on this file
- Average **3.96** days; median **4**; same-day shipment **5.0%** of orders

Ship-mode order counts and median durations (EDA):

| Ship mode | Orders | Median shipping days |
| --- | ---: | ---: |
| Standard Class | 2,994 | 5.0 |
| Second Class | 964 | 3.0 |
| First Class | 787 | 2.0 |
| Same Day | 264 | 0.0 |

![Shipping Analytics — synthetic demo UI](screenshots/07-shipping.png)

**Why it matters.** Confusing order-to-ship wait with delivery SLA reporting leads to the wrong operational conversation. The dashboard keeps the definition narrow so ship-mode comparisons stay about recorded fulfilment lead time from order to ship.

**What a manager could investigate.** For each ship mode, what share of orders falls within two calendar days by region? Are long waits concentrated in specific modes or places?

---

## 14. Business implications and recommendations

Recommendations below stay inside what the evidence supports. They are investigation priorities for a teaching extract, not prescriptions for a live retailer.

1. **Treat sales and profit as paired views.** Keep Technology’s leadership visible, but put Tables, Bookcases, and Supplies — and the **301** loss-making products — on an assortment review list ordered by absolute profit deficit, not by sales alone.
2. **Review high-sales, low-contribution customers.** Do not equate top revenue accounts with top contribution. Start with accounts that lead sales while trailing or losing on recorded profit.
3. **Use discount bands as a diagnostic filter, not a causal proof.** Prioritise Moderate / High / Very High bands where observed profit is negative, then compare product mix and region before proposing rate changes.
4. **Drill West and weaker-margin territories with the same paired lens.** West leads sales; Central’s thinner margin and known loss-making cities/states in the EDA are natural next cuts for a territory pack.
5. **Keep shipping KPIs labelled as order-to-shipment wait.** Report same-day and ≤2-day shares by mode and region without calling them delivery on-time rates unless delivery timestamps exist.
6. **Fix catalog identity where product ids conflict.** Resolving the **32** conflicting product ids improves trust in product-level loss lists before assortment decisions rely on those ranks.
7. **Preserve metric discipline in any reuse of this pattern.** Paired margin, distinct-order counts, and no profit-from-cost imputation are the features that keep the dashboard honest when a new file is uploaded.

---

## 15. Limitations

- Sample Superstore is a **fictitious teaching extract**, not a live retailer dataset, and is not redistributed with this repository.
- **2014** and **2017** are partial calendar years in this extract.
- **Profit** is the recorded column; the app does not calculate it from cost.
- **Discount** results are observational; correlation is not causation.
- **RFM** labels describe selected historical orders; they are not propensity scores.
- **Shipping duration** is not transit time to the customer.
- **Geography** is line text, not geocoded coordinates.
- Explanatory comparisons withhold some statements for very small groups; loss lists may still list small groups.
- Nothing in this study estimates a future order, a future margin, or the effect of changing a discount.
- Public screenshots use the **synthetic demo** for reproducibility; they must not be cited as Sample Superstore evidence.

---

## 16. Technical implementation

| Layer | Choice |
| --- | --- |
| Language | Python 3.14+ |
| Interface | Streamlit 1.68 |
| Tables / charts | pandas, Plotly |
| Analytics | `src/analytics/` (no Streamlit/Plotly imports) |
| Entry point | `dashboard/app.py` with seven pages under `dashboard/pages/` |
| Quality | Schema mapping, retail validation, pytest suite |

Architecture overview: [ARCHITECTURE.md](ARCHITECTURE.md). Upload workflow: [RETAILER_UPLOAD.md](RETAILER_UPLOAD.md). Screenshot capture notes: [screenshots/capture-checklist.md](screenshots/capture-checklist.md).

The public portfolio application validates an order-line table and opens Overview, Sales, Products, Customers, Regions, Discounts, and Shipping. It does not forecast, train a model, or require a login.

---

## 17. Conclusion

This case study shows a complete descriptive-and-diagnostic loop: clean and validate an order-line table, fix metric definitions, quantify sales and profitability, then drill products, customers, regions, discounts, and shipping without overclaiming cause.

The durable analytical result is not a single “insight slogan.” It is a disciplined habit: **pair sales with profit, label shipping correctly, treat discount–loss overlap as a question, and keep demonstration data separate from historical findings.** Those habits are what a graduate analyst or BI practitioner is expected to bring to a hiring conversation — and what this dashboard is built to make visible.

---

### Related documents

| Document | Role |
| --- | --- |
| [KEY_FINDINGS.md](KEY_FINDINGS.md) | Concise verified Sample Superstore findings (public source for the deeper cuts in this case study) |
| [DATA_AND_METHODOLOGY.md](DATA_AND_METHODOLOGY.md) | Metric and preparation rules |
| [ARCHITECTURE.md](ARCHITECTURE.md) | Application structure |
| [RETAILER_UPLOAD.md](RETAILER_UPLOAD.md) | Session upload, mapping, and validation |
| [../README.md](../README.md) | Project overview and quick start |
