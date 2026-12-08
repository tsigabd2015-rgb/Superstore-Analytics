"""How the predictive package is organised, and what it deliberately does not do.

The package prepares a canonical order-line table, checks which predictive
tasks it can support, forecasts monthly sales and product quantity, and scores
customer purchase and future-window sales. It does not draw a chart.
"""

# Predictive analytics foundation

`src/predictive` sits beside `src/analytics`. Analytics describes what has
already happened. This package describes whether a future model could be
attempted, how observed history should be aggregated, and how that model
should be scored. Streamlit is not imported here. A later stage can pass the
session's canonical DataFrame into these functions from
`dashboard/legacy_pages/predictive.py`.

```python
from src.predictive import (
    detect_predictive_capabilities,
    prepare_sales_series,
    chronological_split,
    evaluate_regression,
    naive_baseline,
)

capabilities = detect_predictive_capabilities(canonical)
monthly = prepare_sales_series(canonical, "month")
if monthly.holdout_possible:
    split = chronological_split(monthly.series, "period", horizon=1)
    baseline = naive_baseline(split.train["sales"], horizon=1)
    # A later model would forecast the same horizon.
    # scores = evaluate_regression(split.test["sales"], baseline)
```

## Predictive capabilities

| Task | Required usable fields | Optional fields that are reported when usable |
| --- | --- | --- |
| Sales forecasting | `order_date`, `sales` | quantity, profit, discount, customer, product, category, region, segment |
| Product demand forecasting | `order_date`, `quantity`, and `product_id` or `product_name` | the other product field, category, subcategory, sales, profit |
| Customer purchase prediction | `customer_id`, `order_date`, `sales` | customer name, segment, quantity, profit, category |
| Customer value analysis | `customer_id`, `order_date`, `sales` | profit, quantity, segment, customer name |
| Profitability prediction | `order_date`, `sales`, `profit` | cost, discount, quantity, category, subcategory |

`order_date` and `sales` are mandatory in the canonical schema. Every other
canonical field is optional, and a task that needs one of them stays
unavailable when that field was not mapped.

A field is usable only when the column exists and at least one value can be
used: a real datetime, a finite number, or a non-blank identifier. A column of
entirely missing values does not make a task available. Cost does not stand in
for profit.

An available task is not a statement that the history is long enough or that a
forecast will be accurate. `prepare_sales_series` makes that second check.
Fewer than 3 observed periods cannot support a chronological holdout. Fewer
than 8 observed periods is treated as a short forecasting history. Those
thresholds are data checks, not accuracy guarantees.

## Data preparation principles

- The caller's DataFrame is never modified. Aggregates are new tables.
- The original line values are preserved. Preparation does not drop negatives,
  zeros, duplicates, or undated lines.
- Missing measures stay missing. They are not replaced with zero.
- A recorded zero stays a zero and is counted separately from missing.
- Negative sales and negative profit are kept and included in finite sums.
- Non-finite numbers are counted and left out of those sums.
- Exact duplicate rows are counted and kept, so they still contribute to a sum.
- An order with more than one order date is reported and kept.
- No rows are invented to fill a quiet calendar unless the caller passes
  `fill_missing=True`.

`inspect_predictive_frame` collects those counts. Type checks reuse
`validate_analytics_frame`: a date column must already be a datetime, and a
measure must already be numeric. The upload workflow remains responsible for
parsing.

## Time-series aggregation and missing periods

`prepare_sales_series` accepts `day`, `week`, and `month`. A week starts on
Monday and ends on Sunday. Each row in the returned series is one observed
period. The label is the period's start date.

Undated lines are excluded from the series. Their finite sales are returned as
`undated_sales`. They are not assigned to a nearby date.

Periods inside the first and last observed dates that contain no transactions
are listed in `missing_periods`. They are not given a sales value of zero
unless `fill_missing=True`. A filled row has `observed=False` and sales `0`.
That zero means the caller asked for a complete calendar. It does not mean
customers demanded nothing.

No transaction is therefore not read as zero demand.

`prepare_product_demand` aggregates quantity by period and product identity.
When both `product_id` and `product_name` are present, each distinct pair keeps
its own rows. Two names for one id are a conflict, reported by
`identity_conflicts`, and they are not averaged into one product. Requested
fills cover only the gaps between that product's own first and last observed
period.

## Evaluation metrics

Regression and forecast scores from `evaluate_regression`:

| Metric | What it measures | When it is withheld |
| --- | --- | --- |
| MAE | Average absolute error, in the original units | Never, once the sample is non-empty and finite |
| RMSE | Square root of average squared error; large misses count more | Never, on the same inputs |
| MAPE | Average of absolute error divided by the actual value | Any actual value is zero, because the ratio is undefined |
| MAPE excluding zeros | The same ratio on non-zero actuals only | Every actual value is zero. This is not the error of the full sample |
| WAPE | Total absolute error divided by total absolute actual | The actual values sum to zero |
| R² | Improvement over predicting the mean of the actuals | Fewer than two samples, or the actuals do not vary. Negative R² is worse than the mean |

Classification scores from `evaluate_classification` use labels 0 and 1, with
1 as the positive class:

| Metric | Limitation |
| --- | --- |
| Accuracy | Can look strong when one class dominates |
| Precision | Asks how many predicted positives were positive. Uninformative when class 1 never occurs |
| Recall | Asks how many actual positives were found. Uninformative when class 1 never occurs |
| F1 | Balances precision and recall for class 1 |
| ROC-AUC | Needs a score for class 1, both classes, and at least two samples. Labels alone are not a ranking |
| Average precision | Area under the precision-recall curve. Needs the same ranking inputs as ROC-AUC |

Regression metrics and classification metrics are returned from different
functions so a forecast is not given an accuracy percentage.

## Data leakage prevention

- Future rows are not copied onto earlier periods during aggregation. Adding a
  later transaction changes only that later period.
- `chronological_split` sorts by the period column and puts every training
  period strictly before every test period. A random split is not provided.
- `naive_baseline` and `seasonal_naive_baseline` accept history only. They do
  not take the test actuals as an argument.
- A seasonal step that would fall past the end of history reuses a value
  already produced from earlier history.
- `evaluation_plan` builds selection windows on the prefix that ends where the
  final test window begins. The final window is reserved for reporting the
  chosen model. Choosing the model on that same window would reuse evaluation
  data.
- Scaling, imputation, and feature selection are not fitted here. A later
  training stage must fit them on the training rows of each window only.
- `require_same_horizon` refuses a comparison between forecasts of different
  lengths.

## Time-series validation methodology

Forecasts use a chronological holdout or an expanding rolling origin. The test
block is always the next `horizon` periods after training. Every window in one
plan uses that same horizon. The naive baseline, and the seasonal naive
baseline when a season length is known, are the comparisons a later model has
to beat. Prediction intervals are not produced in this stage; a forecasting
stage should add them where the model can support them.

Rolling-origin windows describe indexes into a series the caller has already
sorted. This stage does not loop over models.

## Known limitations

- Capability detection does not judge seasonality, intermittency, or whether
  eight periods are enough for a particular retailer.
- Filled zeros exist only as an explicit option. Leaving gaps unfilled is the
  default, and some later models will need the caller to choose a treatment.
- Weekly labels depend on weeks ending Sunday.
- Product conflicts are detected from non-missing id and name pairs. A missing
  name does not create a second identity by itself.
- MAPE excluding zeros can look better than the forecast deserved on the zero
  rows.
- Classification is specified for balanced reporting of class 1. It is not a
  customer-churn model.
- No prediction intervals, no fitted scaler, and no saved model file are
  produced.
- The package does not write uploads to disk.

## Monthly sales forecasting

`forecast_monthly_sales` prepares monthly sales, compares the candidates below
on expanding windows, scores the winner once on a final holdout, and refits
that winner on the full history for the future months.

```python
from src.predictive import forecast_monthly_sales

result = forecast_monthly_sales(canonical, horizon=6, fill_missing=False)
result.selected_model
result.final_holdout.metrics.wape.value
result.future
```

Candidates, from simplest to most flexible:

| Model | Forecast | When it is eligible |
| --- | --- | --- |
| `naive` | Repeats the last observed month | At least one training month |
| `seasonal_naive` | Repeats the value from 12 months earlier | Every selection window has a full season |
| `ridge_trend_season` | Ridge regression on a time index and calendar-month indicators | At least 14 training months in every window |
| `ridge_lags` | Ridge regression on lags 1, 2, 3, 6 and 12, plus rolling means of the previous 3 and 12 months | At least 8 complete lag rows in every window |
| `forest_lags` | A random forest on the same lag features, with `random_state=0` | At least 16 complete lag rows in every window |

The primary comparison metric is the mean WAPE across the selection windows
that every eligible model can train. A model that needs more history is left
out when even the longest window is too short. The remaining models are scored
on the same later origins, so a flexible model is not judged on an easier set
of windows. A lower score wins. Equal scores keep the simpler model. If every actual
total is zero, WAPE is undefined and the comparison uses mean MAE instead.
MAPE is reported by `evaluate_regression` and is withheld when any actual
value is zero. Negative actual sales remain in the totals; WAPE uses absolute
actuals, so a return does not make the denominator negative. MAPE also divides
by the absolute actual value when every actual value is non-zero.

Missing months block the forecast until the caller passes `fill_missing=True`.
Those inserted rows have `observed=False` and sales of zero. A month that
contains a recorded sale of zero stays `observed=True`.

The horizon is 1 to 12 months and defaults to 6. The final holdout defaults to
that same length and is removed before any window is scored. After the winner
is chosen, it is fitted on the months before the holdout, scored once, then
fitted again on every available month to produce the future dates. Clipping
negative predictions requires `non_negative=True`. Prediction intervals are
not produced.

## Product demand forecasting

`forecast_product_demand` forecasts monthly quantity for each product. It uses
the same five candidates, expanding windows, WAPE selection, and final holdout
as `forecast_monthly_sales`. It does not draw a chart.

Products are grouped by `product_id` when that column exists. A consistent
`product_name` is kept as the display name. An id with more than one name is
listed in `identity_conflicts` and is not forecast. Lines with no product id
are forecast from `product_name` only when that name maps to one safe product,
or when the name never appears with an id. Blank ids are not gathered into one
product. Category and sub-category are kept when every line agrees.

Missing months between a product's first and last observed month block that
product until `fill_missing=True`. Filling is refused when the missing months
outnumber the observed months, because the series would be mostly imputed.
A filled zero is unobserved. A recorded quantity of zero stays observed.
Negative quantities stay in the history.
Undated quantities stay out of the monthly series. The history minimum does
not guarantee accuracy, and a month with no transaction is not evidence of
zero demand.

```python
from src.predictive import forecast_product_demand

result = forecast_product_demand(canonical, horizon=6, fill_missing=False)
result.eligibility
result.forecasts
result.holdouts
```

## Customer purchase and future customer value

`predict_customer_purchase` estimates whether a customer places at least one
unambiguous order in a future window. `predict_future_customer_value` estimates
that customer's sales total in the same kind of window. The value target is
not profit and it is not a lifetime total. A predicted purchase is not a
guarantee, and a predicted sales total is not an inventory requirement.

```python
from src.predictive import predict_customer_purchase, predict_future_customer_value

purchases = predict_customer_purchase(canonical)
purchases.selected_model
purchases.final_holdout.metrics.f1.value
purchases.predictions

values = predict_future_customer_value(canonical)
values.final_holdout.metrics.wape.value
values.predictions
```

Defaults are an observation window of 180 days, an outcome horizon of 90 days,
monthly observation dates, no extra tenure requirement, one prior order, and
three training snapshot dates. The defaults are not shortened to qualify more
customers. Pass `customer_ids` to score a subset; identified-customer counts
still describe the full table.

### Snapshot rules

The observation date is a month start. Features use orders on or after
`observation date - observation days` and strictly before the observation
date. The outcome uses orders from the observation date until, but not
including, `observation date + horizon days`. The windows do not share a day.
An order on the observation date is an outcome, not a feature.

A snapshot is labelled only when the outcome window ends on or before the last
recorded order date. A later incomplete window is counted and is not stored as
zero sales or as a non-purchase. A complete window with no order has purchase
label 0 and future sales 0. Negative sales stay in the sales target. An order
with negative or zero sales still counts as a purchase event.

### Features

Features use only what was known before the observation date. A customer with
fewer than two prior orders has a missing gap between orders, not a zero gap.
An observation window with no orders has order count 0 and sales 0, because
that empty window was observed. Averages, medians, and maxima stay missing
when the window has no orders. Optional profit, quantity, product, category,
and discount features are omitted when those fields have no usable values.
Missing discount values are left out of the discount average; they are not
replaced with zero. The customer id is not a feature, and customer names are
not returned.

| Feature | Definition |
| --- | --- |
| Orders in window, frequency, active months | Orders, orders per day, and distinct months inside the observation window |
| Days since last purchase, tenure, months since first purchase | Measured from the observation date back to prior orders |
| Average and median days between orders | Gaps between all orders strictly before the observation date |
| Historical and window sales | Sum of order sales before the observation date, and inside the window |
| Average, median, and maximum order value | Order sales inside the observation window |
| Observation month | Calendar month of the observation date |
| Profit, quantity, products, categories, discount | Included only when the canonical field is usable |

Median imputation and standardisation are fit on the training rows of each
window, then applied to that window's later rows. Columns with no training
value are dropped for that fit.

### Customer identity

The rules match customer analytics. Lines with no customer id are not one
artificial customer. A line with no customer id stays on an order that names
exactly one customer. An order with more than one customer id is excluded from
every customer. Lines are summed to orders before frequency and order value
are calculated. Duplicate rows are counted and kept. Undated lines are not
orders. A dated line with a customer id and no order id is its own order.

### Models and holdout

Purchase candidates, from simplest to most flexible:

| Model | Prediction | When it is eligible |
| --- | --- | --- |
| `purchase_rate` | The training purchase rate, as a probability | At least one training row |
| `logistic_regression` | Logistic regression, `random_state=0` | At least 20 training rows, both classes, and a usable feature |
| `random_forest` | A random forest classifier, 100 trees, `max_depth=4`, `random_state=0` | At least 40 training rows, both classes, and a usable feature |

The selection score is the mean average precision on earlier snapshot dates
that contain both classes. Average precision asks whether higher scores belong
to customers who purchase. Equal scores keep the simpler model. F1, ROC-AUC,
and Brier score are reported and are not used to choose the model. A date with
one class does not receive a fabricated precision, recall, F1, ROC-AUC, or
average precision.

The probability stays separate from the class. Candidate thresholds from 0.1
through 0.9 are scored on the earlier validation probabilities. The displayed
class uses the threshold with the highest balanced accuracy. Ties stay closer
to 0.5. That row is a reporting choice. It is not a claim that one threshold
fits every commercial use. The final holdout does not choose the threshold.

When a training window has at least four snapshot dates and its later dates
contain 30 rows and both classes, a sigmoid calibrator is fit on those later
training dates. It is compared with the uncalibrated scores by Brier score on
the earlier validation dates. Calibration is used only when that comparison is
better. It is never fit on the final holdout.

Ranking reports precision, recall, and lift for the top 10 percent and top 20
percent. Ties at the cutoff are included. Lift compares the slice with the
purchase rate in the same population. It is not a causal marketing effect.

Value candidates:

| Model | Prediction | When it is eligible |
| --- | --- | --- |
| `spend_rate` | Window sales multiplied by `horizon / observation days` | At least one training row |
| `ridge` | Ridge regression, `alpha=1` | At least 20 training rows and a usable feature |
| `random_forest` | A random forest regressor, 100 trees, `max_depth=4`, `random_state=0` | At least 40 training rows and a usable feature |
| `two_stage` | Probability of future sales above zero, times expected sales on those rows, plus the mean of the other training rows | At least 20 training rows and 20 rows with future sales above zero |

The comparison score is the mean WAPE on the shared earlier dates. When WAPE
is undefined, the comparison uses mean MAE. The spend-rate baseline is retained
unless another model has a lower mean score and is lower on at least half of
those dates. A complex model is not selected only because it is the least weak
candidate. Negative predictions are kept. Negative future sales stay in the
original target and in the two-stage non-positive average. They are not
deleted. The target remains sales inside the horizon. It is not lifetime value.

Training for a validation date uses earlier snapshots whose outcome windows
already ended on or before that date. Snapshot dates that fall inside the
gap are embargoed for that fit. The latest labelled snapshot is the final
holdout. It is not used to choose the model, the threshold, or the
calibrator. After that one score, the
selected model is refit on every labelled snapshot for the next month-start
prediction, which is after the last recorded order. Customers who appear in
the holdout training rows are reported separately from customers who do not.

False positives are customers predicted to purchase who do not. False
negatives are customers who purchase and were predicted not to.

## Optional gradient boosting

`src/predictive/advanced_models.py` adds XGBoost, LightGBM, and CatBoost when
those packages import. Install them with `pip install -e ".[advanced]"`. A
missing package is reported on the candidate row and is not replaced by
another algorithm. The core naive, seasonal-naive, ridge, forest, logistic,
spend-rate, and two-stage candidates remain.

Each boosting model tries two documented parameter sets on the earlier 80
percent of the training time points passed to that fit. A monthly series is
cut by month. Customer snapshots are cut by whole snapshot dates, so one
date is never on both sides. The final holdout is scored with a model fitted
on earlier dates, and a later refit reuses parameters chosen on those earlier
dates. No class weights are applied. Fits use one CPU thread and seed 0.
Forecast lags are built recursively, so a future month does not use that
month's actual sales.

## Reliability

`src/predictive/reliability.py` reads a finished model run and assigns one of
four statuses: reliable, experimental, insufficient evidence, or not
recommended. Selection of a model is not one of those statuses. The gates are
task-specific. Monthly sales and product demand use WAPE against the naive and
seasonal-naive baselines. Purchase prediction uses average precision, ROC-AUC,
and top-slice lift against the purchase-rate baseline. Future sales uses
holdout WAPE and R² against the spend-rate baseline. A validation win does not
override a weak holdout.

Product demand is judged per product. A reliable product does not make the
catalog reliable. The page shows the status, the selected model, the baseline,
the validation and holdout metrics, and the validation-window summary. It does
not fit another model.

`EvaluationRunSummary` is an in-memory record for a later comparison across
datasets or model versions. This stage does not write that record to disk.

## Planned next stages

The Predictive Analytics page displays the monthly sales forecast, the
product demand forecast, these customer models, and the reliability reading
for each. The page calls the public engines and `src/predictive/reliability.py`.
It does not fit a second model. Product filters on that page choose which
product is shown. They do not remove products from the catalog counts. A
customer id filter chooses which predictions are shown and does not refit the
engines.

Stage 7J adds the optional boosting candidates to those same engines. Stage 7K
adds `src/predictive/config.py`. The standard budget keeps every installed
candidate, the two documented boosting configurations, one CPU thread, and
seed 0. Resource-constrained mode is opt-in: advanced models are skipped,
product evaluation stops after 250 products, and fitting stops after 120
seconds. A skipped candidate stays in the comparison with a skip reason. A
time limit adds a warning that the comparison is incomplete. Feature matrices
are fit again for each candidate. They are not cached by object identity,
because a later candidate must not see another model's matrix. The reliability
gates stay as they are. A later stage needs a separate approval.

Each later stage should keep the model code outside the dashboard and keep the
final evaluation window out of model selection.
