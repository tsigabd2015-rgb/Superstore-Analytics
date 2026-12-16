# Data and methodology

This note records the Sample Superstore table as this project uses it, and the metric rules in `src/analytics/`. The rules below were checked against that code. Where the sample file happens to make two formulas equal, the page says so.

The dashboard is historical. It does not forecast, and it does not treat RFM labels as a prediction.

## Source table

`src/data/inspect_dataset.py` expects the original file at `data/raw/superstore.csv`:

- 9,994 data rows
- 21 columns
- Encoding treated as Latin-1
- Dates stored as month/day/year text

The 21 original columns, in the project’s data dictionary, are:

| Column | How the project reads it |
| --- | --- |
| Row ID | Surrogate line number. Not a business key, and not kept in the cleaned analysis table. |
| Order ID | Customer order. Several lines usually share one id. |
| Order Date | Date the order was placed. |
| Ship Date | Date the order shipped. Not a delivery date. |
| Ship Mode | Recorded service level. |
| Customer ID | Customer key. |
| Customer Name | Display label. Not the customer key. |
| Segment | Recorded market segment, such as Consumer, Corporate, or Home Office. |
| Country, City, State, Postal Code, Region | Place text on the line. Postal codes are text so a leading zero can be kept. |
| Product ID, Category, Sub-Category, Product Name | Product identity and merchandise groups. |
| Sales | Recorded line sales. Not derived from other fields. |
| Quantity | Units on the line. |
| Discount | Recorded discount. The analytics do not rescale it. |
| Profit | Recorded line profit. Not calculated from sales and cost. Negative values are losses. |

The file used with this project matches the familiar fictitious Superstore extract published as sample teaching data. That publication was not found to grant permission to copy the file into this repository. The CSV is gitignored.

For a runnable demonstration without that extract, use the fictional file documented in [data/demo/README.md](../data/demo/README.md). Portfolio findings for the teaching extract are summarised in [KEY_FINDINGS.md](KEY_FINDINGS.md). Obtain Sample Superstore yourself from Tableau’s sample-data page when you want Path B: https://public.tableau.com/app/resources/sample-data

Recorded order dates run from **3 January 2014** through **30 December 2017**. A total for 2014 or 2017 is not a total for a full calendar year.

## Preparation and validation

The public app does not clean the file at startup. It reads `data/processed/superstore_cleaned.csv`.

`src/data/clean_dataset.py` is the preparation script. It reads the raw rows from the local SQLite table `raw_superstore`, so `src/data/create_database.py` has to load the CSV first. Cleaning, as implemented:

- Parses order and ship dates.
- Restores confirmed four-digit postal codes for listed northeastern states where the integer form had dropped a leading zero.
- Trims product-name edges.
- Keeps sales, profit, quantity, discount, and negative-profit rows as recorded. It does not impute profit and does not drop loss-making lines.

The script can also write a features file with derived columns such as order year, a line-level shipping-day count, and a line-level margin. The seven dashboard pages do not read that features file. They call `src/analytics/` on the active order-line table.

That preparation path is only for the Sample Superstore extract. A retailer upload does not go through SQLite, does not receive the northeastern postal-code padding, and does not use the cleaner's fixed month/day/year parse. The upload is read as text, mapped to the canonical fields, and kept in the browser session.

The cleaned frame loaded for a new session has these 20 columns: `category`, `city`, `country`, `customer_id`, `customer_name`, `discount`, `order_date`, `order_id`, `postal_code`, `product_id`, `product_name`, `profit`, `quantity`, `region`, `sales`, `segment`, `ship_date`, `ship_mode`, `state`, `sub_category`. Row ID is absent. The schema can accept a `cost` column, and this cleaned file does not have one. Profit is never calculated from cost.

At startup `dashboard/canonical_loader.py` maps the cleaned sample through `src/data/schema.py` and validates it when `data/processed/superstore_cleaned.csv` is present. `order_date` and `sales` are required. If that file is missing or fails validation, the session has no dataset, the page says so, and no other file is loaded in its place. The upload screen remains available. Before a measure is calculated, `validate_analytics_frame` copies the table and blanks non-finite sales and profit to missing. A recorded zero stays zero. Rows are not deleted.

## Retailer uploads and the canonical row

A retailer file uses the same grain: one row is one order line, not necessarily one whole order. Several lines may share one order id. The original columns are not renamed in the uploaded table. The canonical table is a separate copy used by the seven sections.

| Role | Canonical fields | Effect |
| --- | --- | --- |
| Required | `order_date`, `sales` | Missing either one blocks publication. |
| Conditional | `order_id`, `profit` | The file can be published without them. Order counts need `order_id`. Margin and profit totals need `profit`. |
| Optional | Ship, customer, place, product, quantity, discount, and `cost` | Absent fields leave the related measure unavailable. `cost` is never used to calculate profit. |

Mapping accepts a known header after ignoring capitalisation and treating spaces, underscores, hyphens, and slashes alike. It does not guess a similar name. An ambiguous header, and two headers that match one field, stay unmapped until the user chooses. The user can also leave an optional column unmapped.

### Dates

The sample cleaner parses its own file as month/day/year. A retailer upload does not inherit that rule.

The upload screen starts on **Automatic (unambiguous dates only)**. An unambiguous value, such as `2026-03-15`, can be read. A value such as `02/03/2016` is rejected as ambiguous until the user selects `MM/DD/YYYY`, `DD/MM/YYYY`, or `YYYY-MM-DD`. The original text is kept for review. The interpreted date is what the date filter and the analytics use. Lines whose order date still cannot be read stay in the file and fall outside the date range. They are not dropped, and the missing date is not filled in.

### Validation and publication

`validate_retail_quality()` checks the mapped table and does not change the input.

| Severity | Publication |
| --- | --- |
| Error | The dataset cannot be published. Typical errors are a missing or unreadable order date, an ambiguous date with no selected format, and a missing or non-numeric sales value. |
| Warning | Publication waits for an explicit acceptance. The warnings remain on the result after acceptance. They are not deleted. |
| Informational | Publication is allowed. Zero sales, a discount recorded above 1, a missing profit, and a repeated order id are notices, not defects by themselves. |

A recorded negative profit is kept. It is not an error and it is not rewritten. A missing profit stays missing. The app does not impute profit, sales, quantity, or discount, and it does not delete invalid rows. Blocking errors stop the whole dataset from becoming active. They do not silently remove the bad lines.

Publication copies the canonical table into the session's active dataset. Activation runs the same quality check on that canonical table again. Informational notices do not need acceptance. Warnings do. Errors cannot be accepted away. The downloaded findings CSV uses a zero-based `row_position`. The screen shows that position plus one. Formula-like text in the CSV is prefixed with an apostrophe, and a plain negative number is unchanged. **Restore Sample Superstore** discards that session copy and loads the cleaned sample again when that file can be read. If it cannot, the session is left without a dataset and the upload is still not written to disk. Neither action writes the upload onto the sample CSV or into SQLite. The upload is not stored after the session ends, and there is no per-user account boundary around it.

### Missing fields

If a column is absent, the measure that needs it is unavailable. The page still opens.

- No `profit`: profit and margin say that profit was not recorded and is not calculated from cost. They are not shown as zero.
- No `order_id`: order counts are unavailable. Lines are not counted as orders.
- No customer id: the customer page explains that it needs `customer_id`, `order_date`, and `sales`.
- No product id, product name, or category: product analysis explains what is missing. A category without a product id can still show category sales. Distinct products stay unavailable.
- No country, region, state, or city: regional analysis is unavailable.
- No discount: discount analysis is unavailable.
- No ship date and no ship mode: shipping analysis is unavailable. A ship date is not treated as a delivery date.

An empty date selection inside the active dataset's own bounds uses the shared empty-date notice. It does not reuse the Sample Superstore date span for a retailer file.

## Sales, profit, and margin

Sales is the sum of finite line sales. Profit is the sum of finite line profit. Missing values are skipped. They are not filled with zero.

Orders are the count of distinct non-missing `order_id` values. Order lines are not counted as orders. Overview labels this **Total Orders**. Sales labels the same count **Unique Orders**.

Average order value is sales on lines that have an order id, divided by the number of distinct order ids. On this cleaned file every analysed line has an order id, so the figure is total sales divided by 5,009, which is **$458.61**.

Profit margin uses paired lines only:

- A line is included only when sales and profit are both recorded and finite.
- That line’s sales and profit both enter the ratio.
- A line with missing profit stays in the sales total and the order count, and its sales stay out of the margin.
- A recorded profit of zero stays in the margin.
- If no line has both values, the margin is unavailable: “Aggregate margin needs both profit and sales.”
- If paired sales sum to zero, the margin is unavailable: “Aggregate margin is undefined because total sales are zero.”

The ratio is stored as a fraction and shown as a percent with one decimal place. Group tables keep full recorded sales and profit. Only the margin column uses the paired lines in that group.

On this cleaned file, missing profit is 0 and recorded profit covers all 9,994 lines. Paired margin and total profit divided by total sales are the same number: about 12.47%, displayed as **12.5%**. That equality is a property of this file, not the general rule.

`profit_margin(profit_total, sales_total)` still divides two numbers that the caller has already paired. The dashboard totals do not use it as a shortcut across lines that lack profit.

## Date filtering

Every public page calls the shared order-date control. The picker is limited to the earliest and latest order dates in the active dataset, so an empty result is a gap inside that span, not a start date before that dataset begins. A retailer upload does not inherit the Sample Superstore span of 3 January 2014 through 30 December 2017.

The filter keeps lines whose order date is on or between the two selected dates. Lines with no order date are excluded. The end date must not be earlier than the start date.

A check on 15–31 January 2015 returns 20 lines, 13 orders, sales $11,023.42, and profit −$1,926.96. Resetting the control returns the full-range totals in the README.

An empty date range shows: “No order lines fall within the selected dates. Historical analysis and comparisons are unavailable for this selection.” A category or region filter that empties a non-empty date window uses a different note: “No order lines match the selected filters.”

## Customers and RFM

Customers are `customer_id`. Lines with no customer id are excluded from customer rankings. An order whose lines name more than one customer id is ambiguous: those lines are excluded from every customer.

Frequency is the number of unambiguous orders. Monetary value is sales. Recency is days since the last order. The reference date is one day after the latest order date in the table being scored, or a date the caller supplies. The calendar date on the computer is not used.

Scores are quintiles from 1 to 5. Tied customers share a score. Five is the most recent, the highest frequency, or the highest sales. A dimension is left unscored when fewer than five customers have a value or the value does not vary.

Segments are applied in this order:

| Segment | Rule |
| --- | --- |
| Champions | Recency, frequency, and monetary scores are all 4 or 5. |
| Loyal Customers | Frequency is 4 or 5, monetary is 3 or higher, and recency is 3 or higher. |
| Potential Loyalists | Recency is 4 or 5, and frequency and monetary are both 2 or higher. |
| Recent Customers | Recency is 4 or 5 and frequency is 1. |
| At Risk | Recency is 1 or 2, and frequency and monetary are both 3 or higher. |
| Hibernating | Recency is 1 or 2 and frequency is 1 or 2. |
| Other Customers | Any other pattern, or a missing score. |

These labels describe customers inside the selected dates. They are not a forecast of who will buy next. The recorded `segment` column (Consumer, Corporate, Home Office) is a different field. The customer-page dropdown filters the RFM labels, not that column.

On the full range, with no RFM filter, the page shows 793 identified customers and 781 with more than one order (98.5%). Attributed sales are $2,297,200.86.

Repeat purchase counts customers with more than one order in the selection. The reading says it is not a forecast of future orders.

### Contribution percentages

Sales contribution is the customer’s sales divided by sales for all customers in the selected dates. Profit contribution is the customer’s profit divided by recorded profit for all customers in those dates.

The RFM dropdown changes which customers are listed. It does not change those denominators. Rank numbers and RFM scores stay the values from the full date selection.

Profit contribution is unavailable when selected profit is missing, zero, or negative. The notes are:

- Zero: “Profit contribution is undefined because total profit is zero.”
- Negative: “Profit contribution is unavailable because total profit is negative.”

A negative group inside a positive total can still show a negative share. That share is intentional. A missing group profit stays missing and is not treated as zero.

The same withholding rule is used for other profit-contribution charts, not only customers.

## Discounts

A discount is accepted when it is finite and at least zero. Values are not rescaled: a recorded 0.15 stays 0.15, and a recorded 15 stays 15. Missing discounts stay missing. Negative and non-finite discounts are invalid, are left out of the bands, and are not treated as zero.

Default bands:

| Band | Recorded value |
| --- | --- |
| No Discount | Exactly 0 |
| Low | Greater than 0 and at most 0.20 |
| Moderate | Greater than 0.20 and at most 0.40 |
| High | Greater than 0.40 and at most 0.60 |
| Very High | Greater than 0.60 and at most 1 |

An accepted value above 1 matches no default band and is reported as Unbanded.

Average discount is the unweighted mean of accepted line rates, including zeros. It is not weighted by sales.

On the full range the average is 0.156203, the median is 0.2, 5,196 lines are discounted (52.0%) across 2,954 orders, and 4,798 lines have a zero discount. None are missing or invalid in this file.

Band tables show the profit recorded on those lines. The page states that the figures do not show that a discount caused the profit.

## Shipping duration

Duration is ship date minus order date, in calendar days. It is the wait from order to shipment. It is not the time to deliver the goods, and a longer duration is not labelled late.

A duration is kept when both dates are present, they agree across the order’s lines, and the ship date is not before the order date. One order contributes one duration. Line durations are not averaged.

Missing dates are excluded and are not treated as zero days. A ship date before the order date is invalid and excluded. An order whose lines do not share one order date and one ship date is inconsistent and is not given a duration.

On this file all 5,009 orders have one valid duration. The average is 3.96 calendar days, the median is 4, and same-day shipment is 5.0% of orders. The default threshold is 2 calendar days. “Within threshold” means the duration is 2 days or fewer. It does not mean the shipment was on time.

## Missing profit

Coverage is reported only when the incomplete count is greater than zero, so this Superstore file does not add extra Overview cards.

Incomplete profit means missing or non-finite. A recorded zero is complete. The notice states the incomplete count, the share of lines, the recorded count, and that those sales stay out of the margin.

When the profit column is absent, the profit KPI says profit was not recorded and is not calculated from cost. When the column exists but the selected dates have no lines, the note is the empty-date note rather than “profit was not recorded.”

## Interpretation cautions

- Association is not cause. A high discount band with negative profit is a description of those lines.
- Small groups still appear in loss lists. Explanatory comparisons wait until a group has at least five lines.
- Customer and place names are labels in a teaching file.
- Partial years should not be compared with full years as if the calendars matched.
- A profit-contribution chart that disappears on a short range is applying the zero or negative rule, not dropping customers.
- The sample has no missing profit. A different extract can show a margin that covers fewer lines than the sales total.
- Nothing on the page estimates a future order, a future margin, or the effect of changing a discount.
