# Uploading a retailer file

The upload screen has five steps: Upload, Map, Validate, Preview, and Confirm. The file stays in memory for the browser session. It is not written over the sample files, and it is not kept for the next session.

## Upload

The screen accepts CSV and Excel `.xlsx`. It shows the file name, format, size, row count, column count, the original column names, and the first rows. An empty file, a missing header, or an unsupported name stops with a short explanation. The uploaded bytes are not rewritten. Legacy Excel `.xls` is not available: the reader asks for `xlrd` 2.0.1 or newer, and that package is not installed and is not a project dependency. `.xlsx` needs `openpyxl`, which is pinned in `requirements-dashboard.txt`.

For a quick demonstration without Sample Superstore, you can upload [`data/demo/synthetic_retail_demo.csv`](../data/demo/synthetic_retail_demo.csv). See [data/demo/README.md](../data/demo/README.md).

## Map

The app suggests a canonical field when the header matches a known name. Matching ignores capitalisation and treats spaces, underscores, hyphens, and slashes as the same character. It does not guess a near miss. A header that could mean more than one field, such as Date or Amount, stays unmapped until you confirm it. If two columns match the same field, neither is used until you choose one. You can change any suggestion, or leave an optional column unmapped. Two columns cannot share one canonical field.

| Role | Fields | What it means |
| --- | --- | --- |
| Required | Order date, sales | The file cannot be published without both. |
| Conditional | Order id, profit | Publication does not require them. Orders, margin, and some other measures do. |
| Optional | Ship date, ship mode, customer, place, product, quantity, discount, and cost | Use them when the file has them. Cost is stored only. It is never turned into profit. |

## Validate

Each finding is an error, a warning, or an informational notice.

| Severity | What happens |
| --- | --- |
| Error | Blocks publication. Examples include a missing order date or sales value, a date that is not a date, an ambiguous date that was not given a format, and a sales value that is not a number. |
| Warning | The dataset can be published only after you tick **I have reviewed the warnings and accept them**. Examples include negative sales, a bad quantity, an invalid discount, a duplicate line, and an order whose lines disagree. |
| Informational | Does not block publication. Examples include zero sales, a discount above 1, a missing profit, and several lines that share one order id. |

The screen lists the findings separately, with the row, the rule, an explanation, and a recommended action. It also shows how many rows are valid, how many have warnings, and how many have errors. You can download a CSV of the findings. In that file, `row_position` is zero-based; the screen shows the same position plus one. A text cell that would start a spreadsheet formula is prefixed with an apostrophe, and the original characters stay after it. A plain negative number is left unchanged. No row is deleted. A recorded negative profit is kept and is not an error. Profit is not calculated from cost, and a missing profit stays missing.

Dates use **Automatic (unambiguous dates only)** unless you choose `MM/DD/YYYY`, `DD/MM/YYYY`, or `YYYY-MM-DD`. A value such as 02/03/2016 is not guessed. The original text remains visible next to the interpreted date.

## Preview

One view is the original upload. The other is the canonical table after mapping, dates, and numbers have been read. The canonical view is a transformed copy. The source values remain available for review.

## Confirm

**Publish for the next phase** makes that canonical table the active dataset for the seven sections in this browser session. Errors hide that button. Warnings require the acceptance tick. Informational notices do not. The sample CSV, the processed file, and the SQLite database are not changed.

The sidebar then shows the active dataset name, row count, column count, order-date range when dates exist, and whether the dataset is Sample Superstore or a retailer upload. It does not show customer names or source cells. While a retailer file is active, **Restore Sample Superstore** loads the cleaned sample again and drops the upload from the session. The upload screen has the same restore action. Switching datasets clears cached results and saved filters, and the date control uses the new dataset's own earliest and latest order dates.

A section whose columns are missing stays open. Measures that can be calculated are shown. Measures that cannot say they are unavailable, or the page explains which fields are missing. Those measures are not shown as zero. Sales needs an order date and sales. Products need sales and a product id, product name, or category. Customers need a customer id, an order date, and sales. Regions need sales and a country, region, state, or city. Discounts need discount and sales. Shipping needs an order date and a ship date or ship mode. Profit needs recorded sales and profit.

## Related documents

- [DATA_AND_METHODOLOGY.md](DATA_AND_METHODOLOGY.md) — metric rules and Sample Superstore preparation
- [ARCHITECTURE.md](ARCHITECTURE.md) — upload data flow in the application structure
- [data/demo/README.md](../data/demo/README.md) — synthetic demonstration file
