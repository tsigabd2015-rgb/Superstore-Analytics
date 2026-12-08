"""Structured results for predictive checks, preparation, and evaluation.

The objects describe checks, prepared history, evaluation scores, and a
monthly sales forecast. A forecast result does not include a fitted model
object or a prediction interval.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import pandas as pd


@dataclass(frozen=True)
class PredictiveCapability:
    """Whether one future predictive task can be attempted."""

    name: str
    available: bool
    missing_fields: tuple[str, ...]
    optional_fields_available: tuple[str, ...]
    message: str


@dataclass(frozen=True)
class IdentityConflict:
    """One identifier that points at more than one other identity value."""

    field: str
    value: str
    other_field: str
    other_values: tuple[str, ...]


@dataclass(frozen=True)
class PredictiveInspection:
    """Explicit data issues. Nothing in this report was deleted or imputed."""

    row_count: int
    duplicate_row_count: int
    negative_sales_count: int | None
    zero_sales_count: int | None
    missing_sales_count: int | None
    non_finite_sales_count: int | None
    negative_profit_count: int | None
    undated_count: int | None
    inconsistent_order_count: int | None
    identity_conflicts: tuple[IdentityConflict, ...]
    messages: tuple[str, ...]


@dataclass(frozen=True)
class SalesSeriesPreparation:
    """Sales aggregated to one row per observed period, plus the gaps.

    ``series`` is a new table. Periods with no transaction are listed in
    ``missing_periods`` and are added to ``series`` only when the caller
    set ``fill_missing``. A filled zero is a requested treatment, not evidence
    that demand was zero.
    """

    frequency: str
    series: pd.DataFrame
    observed_start: date | None
    observed_end: date | None
    observed_period_count: int
    missing_period_count: int
    missing_periods: tuple[str, ...]
    fill_missing: bool
    undated_line_count: int
    undated_sales: float | None
    negative_sales_count: int
    zero_sales_count: int
    missing_sales_count: int
    duplicate_row_count: int
    holdout_possible: bool
    ready_for_forecasting: bool
    history_note: str


@dataclass(frozen=True)
class ProductDemandPreparation:
    """Quantity aggregated without merging conflicting product identities."""

    frequency: str
    series: pd.DataFrame
    identity_fields: tuple[str, ...]
    observed_start: date | None
    observed_end: date | None
    observed_period_count: int
    missing_period_count: int
    fill_missing: bool
    undated_line_count: int
    identity_conflicts: tuple[IdentityConflict, ...]
    missing_quantity_count: int
    negative_quantity_count: int
    holdout_possible: bool
    ready_for_forecasting: bool
    history_note: str


@dataclass(frozen=True)
class MetricValue:
    """One metric, or an explicit reason it was not calculated."""

    name: str
    value: float | None
    sample_count: int
    note: str | None


@dataclass(frozen=True)
class RegressionEvaluation:
    """Regression and forecast scores for one aligned actual/predicted pair."""

    sample_count: int
    zero_actual_count: int
    mae: MetricValue
    rmse: MetricValue
    mape: MetricValue
    mape_excluding_zeros: MetricValue
    wape: MetricValue
    r2: MetricValue


@dataclass(frozen=True)
class ClassificationEvaluation:
    """Binary classification scores. The positive class is 1."""

    sample_count: int
    accuracy: MetricValue
    precision: MetricValue
    recall: MetricValue
    f1: MetricValue
    roc_auc: MetricValue
    average_precision: MetricValue


@dataclass(frozen=True)
class ChronologicalSplit:
    """A past training block and a later test block.

    Training periods all end before the first test period. The split is not
    random.
    """

    train: pd.DataFrame
    test: pd.DataFrame
    horizon: int
    period_column: str


@dataclass(frozen=True)
class ForecastWindow:
    """Index bounds for one chronological window.

    ``train`` is ``[0, train_end)`` and ``test`` is ``[test_start, test_stop)``
    on a series that the caller has already sorted in time.
    """

    train_end: int
    test_start: int
    test_stop: int
    horizon: int
    role: str


@dataclass(frozen=True)
class EvaluationPlan:
    """Selection windows that stop before the final evaluation window.

    The final window is the only block that should report the chosen model's
    accuracy. Fitting or choosing a model on that block would use evaluation
    data twice.
    """

    selection_windows: tuple[ForecastWindow, ...]
    final_window: ForecastWindow


@dataclass(frozen=True)
class ForecastConfiguration:
    """Choices that define one monthly sales forecast run."""

    horizon: int
    season_length: int
    holdout_size: int
    min_train: int
    fill_missing: bool
    non_negative: bool
    primary_metric: str


@dataclass(frozen=True)
class ModelComparison:
    """One candidate scored on the selection windows only."""

    model: str
    eligible: bool
    window_count: int
    metrics: RegressionEvaluation | None
    mean_wape: float | None
    mean_mae: float | None
    exclusion_reason: str | None
    fit_seconds: float | None = None


@dataclass(frozen=True)
class WindowForecastScore:
    """The score for one model on one expanding window."""

    model: str
    train_end: int
    test_start: int
    test_stop: int
    metrics: RegressionEvaluation


@dataclass(frozen=True)
class HoldoutEvaluation:
    """One evaluation of the selected model on the reserved final periods."""

    model: str
    periods: tuple[str, ...]
    actual: tuple[float, ...]
    predicted: tuple[float, ...]
    metrics: RegressionEvaluation


@dataclass(frozen=True)
class MonthlyForecast:
    """Historical series, selection, final holdout, and future months.

    ``status`` is ``forecast`` when a model was selected, or
    ``insufficient_history`` when scores would not be meaningful.
    Future rows are predictions. Historical rows stay on ``history``.
    """

    status: str
    configuration: ForecastConfiguration
    history: SalesSeriesPreparation
    comparison: tuple[ModelComparison, ...]
    window_scores: tuple[WindowForecastScore, ...]
    selected_model: str | None
    selection_reason: str
    final_holdout: HoldoutEvaluation | None
    future: pd.DataFrame
    warnings: tuple[str, ...]
    reference_holdouts: tuple[HoldoutEvaluation, ...] = ()


@dataclass(frozen=True)
class ProductEligibility:
    """Whether one product has a monthly quantity history that can be forecast.

    Meeting the history minimum does not guarantee forecast quality. A missing
    month is not recorded as zero demand unless the caller asked for that fill.
    """

    product_id: str | None
    product_name: str | None
    category: str | None
    sub_category: str | None
    observed_months: int
    first_month: str | None
    last_month: str | None
    total_quantity: float | None
    missing_periods: tuple[str, ...]
    negative_quantity_periods: int
    undated_quantity: float | None
    eligible: bool
    reason_code: str
    reason: str | None
    metadata_note: str | None


@dataclass(frozen=True)
class ProductModelScore:
    """One candidate for one product, scored before the final holdout."""

    product_id: str | None
    product_name: str | None
    model: str
    eligible: bool
    selected: bool
    window_count: int
    mean_wape: float | None
    pooled_wape: float | None
    mae: float | None
    rmse: float | None
    mape: float | None
    r2: float | None
    exclusion_reason: str | None


@dataclass(frozen=True)
class ProductHoldoutResult:
    """The selected model scored once on the reserved final months."""

    product_id: str | None
    product_name: str | None
    model: str
    periods: tuple[str, ...]
    mae: float | None
    rmse: float | None
    wape: float | None
    mape: float | None
    r2: float | None
    naive_wape: float | None = None
    seasonal_naive_wape: float | None = None


@dataclass(frozen=True)
class ProductSelection:
    """The model chosen for one product from the pre-holdout windows."""

    product_id: str | None
    product_name: str | None
    selected_model: str
    selection_reason: str


@dataclass(frozen=True)
class ProductDemandForecast:
    """Eligibility, identity conflicts, selection, holdout, and future quantities.

    ``forecasts`` contains future months only. ``history`` contains observed
    months and, when requested, unobserved filled months. Conflicting product
    identities are reported and are not forecast as one series.
    """

    status: str
    configuration: ForecastConfiguration
    forecasts: pd.DataFrame
    history: pd.DataFrame
    model_scores: tuple[ProductModelScore, ...]
    selections: tuple[ProductSelection, ...]
    holdouts: tuple[ProductHoldoutResult, ...]
    eligibility: tuple[ProductEligibility, ...]
    identity_conflicts: tuple[IdentityConflict, ...]
    excluded_line_count: int
    undated_quantity: float | None
    forecast_product_count: int
    predicted_quantity_total: float | None
    warnings: tuple[str, ...]


@dataclass(frozen=True)
class CustomerSnapshotConfiguration:
    """Windows and history rules for one customer-model run.

    The observation window ends at the observation date. The outcome window
    starts on that date. The two windows do not share a day.
    """

    observation_days: int
    horizon_days: int
    snapshot_frequency: str
    min_history_days: int
    min_prior_orders: int
    min_train_snapshots: int


@dataclass(frozen=True)
class CustomerDataQuality:
    """Customers, orders, and snapshots that the model was allowed to use."""

    identified_customers: int
    modelled_customers: int
    customers_with_labelled_snapshots: int
    customers_with_insufficient_history: int
    missing_customer_id_lines: int
    ambiguous_order_count: int
    ambiguous_line_count: int
    excluded_line_count: int
    duplicate_row_count: int
    undated_line_count: int
    negative_sales_count: int
    zero_sales_count: int
    missing_sales_count: int
    customers_with_one_order: int
    customers_with_repeat_orders: int
    labelled_snapshot_count: int
    incomplete_snapshot_count: int
    profit_available: bool
    quantity_available: bool
    product_available: bool
    discount_available: bool
    category_available: bool
    notes: tuple[str, ...]


@dataclass(frozen=True)
class PurchaseClassBalance:
    """Purchase labels. Development and holdout are counted separately."""

    labelled_positive: int
    labelled_negative: int
    development_positive: int
    development_negative: int
    holdout_positive: int | None
    holdout_negative: int | None
    note: str


@dataclass(frozen=True)
class ValueTargetSummary:
    """Future-sales targets. Zeros are complete windows with no purchase."""

    sample_count: int
    zero_count: int
    negative_count: int
    mean: float | None
    median: float | None
    minimum: float | None
    maximum: float | None
    missing_target_count: int
    note: str


@dataclass(frozen=True)
class CustomerCohortScore:
    """Holdout score for customers the training set had already seen, or had not."""

    cohort: str
    sample_count: int
    metrics: ClassificationEvaluation | RegressionEvaluation | None
    note: str | None


@dataclass(frozen=True)
class CustomerModelComparison:
    """One candidate scored on the pre-holdout snapshot dates only."""

    model: str
    eligible: bool
    window_count: int
    metrics: ClassificationEvaluation | RegressionEvaluation | None
    primary_metric: str
    primary_score: float | None
    confusion: tuple[int, int, int, int] | None
    exclusion_reason: str | None
    window_scores: tuple[float | None, ...] = ()
    fit_seconds: float | None = None


@dataclass(frozen=True)
class CustomerHoldout:
    """The selected model scored once on the latest labelled snapshot date."""

    model: str
    observation_date: date
    sample_count: int
    customer_ids: tuple[str, ...]
    actual: tuple[float, ...]
    predicted: tuple[float, ...]
    probabilities: tuple[float, ...] | None
    metrics: ClassificationEvaluation | RegressionEvaluation
    confusion: tuple[int, int, int, int] | None
    false_positive_count: int | None
    false_negative_count: int | None
    seen_customers: CustomerCohortScore | None
    new_customers: CustomerCohortScore | None
    note: str


@dataclass(frozen=True)
class ProbabilityReliability:
    """Probability scores. Calibration was fit on earlier training rows only."""

    sample_count: int
    brier: float | None
    log_loss: float | None
    calibration_error: float | None
    calibrated: bool
    note: str


@dataclass(frozen=True)
class ThresholdAssessment:
    """One decision threshold scored on earlier validation snapshots."""

    threshold: float
    precision: float | None
    recall: float | None
    f1: float | None
    specificity: float | None
    balanced_accuracy: float | None
    predicted_positive_rate: float | None
    reporting_choice: bool


@dataclass(frozen=True)
class RankingAssessment:
    """Precision, recall, and lift for one top slice of ranked customers.

    Lift compares that slice with the positive rate in the same population.
    It is not a causal estimate of a marketing action.
    """

    fraction: float
    population_count: int
    selected_count: int
    precision: float | None
    recall: float | None
    lift: float | None
    note: str | None


@dataclass(frozen=True)
class SalesGroupScore:
    """Holdout error for zero, positive, or negative future sales."""

    group: str
    sample_count: int
    mae: float | None
    total_actual: float | None
    total_predicted: float | None


@dataclass(frozen=True)
class CustomerPurchasePrediction:
    """Future purchase scores and the chronological evaluation behind them.

    ``predictions`` are unscored future snapshots. They are not a customer
    lifetime value and they are not a guarantee of a later order.
    """

    status: str
    configuration: CustomerSnapshotConfiguration
    quality: CustomerDataQuality
    methodology: str
    class_balance: PurchaseClassBalance | None
    predictions: pd.DataFrame
    comparison: tuple[CustomerModelComparison, ...]
    selected_model: str | None
    selection_reason: str
    final_holdout: CustomerHoldout | None
    prediction_date: date | None
    validation_dates: tuple[date, ...]
    holdout_training_dates: tuple[date, ...]
    embargoed_dates: tuple[date, ...]
    feature_columns: tuple[str, ...]
    warnings: tuple[str, ...]
    decision_threshold: float | None = None
    reporting_f1: float | None = None
    threshold_comparison: tuple[ThresholdAssessment, ...] = ()
    validation_reliability: ProbabilityReliability | None = None
    holdout_reliability: ProbabilityReliability | None = None
    validation_ranking: tuple[RankingAssessment, ...] = ()
    holdout_ranking: tuple[RankingAssessment, ...] = ()


@dataclass(frozen=True)
class CustomerValuePrediction:
    """Future window-sales scores and the chronological evaluation behind them.

    The target is sales inside one future window. It is not customer lifetime
    value, profit, or an inventory requirement.
    """

    status: str
    configuration: CustomerSnapshotConfiguration
    quality: CustomerDataQuality
    methodology: str
    target_summary: ValueTargetSummary | None
    predictions: pd.DataFrame
    comparison: tuple[CustomerModelComparison, ...]
    selected_model: str | None
    selection_reason: str
    final_holdout: CustomerHoldout | None
    prediction_date: date | None
    validation_dates: tuple[date, ...]
    holdout_training_dates: tuple[date, ...]
    embargoed_dates: tuple[date, ...]
    feature_columns: tuple[str, ...]
    warnings: tuple[str, ...]
    baseline_model: str | None = None
    baseline_score: float | None = None
    beats_baseline: bool = False
    group_scores: tuple[SalesGroupScore, ...] = ()
    negative_target_count: int = 0
    two_stage_note: str = ""
    baseline_holdout_wape: float | None = None
