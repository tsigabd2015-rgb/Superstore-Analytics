"""Commercial reliability gates for the four predictive tasks.

A selected model is not treated as reliable. Each task has its own evidence
rules. The gates read scores the engines already produced. They do not refit
a model and they do not use one dataset's published scores as a threshold.
"""

from __future__ import annotations

from dataclasses import dataclass
from statistics import median, pstdev

from src.predictive.types import (
    CustomerPurchasePrediction,
    CustomerValuePrediction,
    MonthlyForecast,
    ProductDemandForecast,
    ProductEligibility,
    ProductHoldoutResult,
    ProductModelScore,
)

RELIABLE = "reliable"
EXPERIMENTAL = "experimental"
INSUFFICIENT = "insufficient_evidence"
NOT_RECOMMENDED = "not_recommended"

STATUS_LABELS = {
    RELIABLE: "Reliable",
    EXPERIMENTAL: "Experimental",
    INSUFFICIENT: "Insufficient evidence",
    NOT_RECOMMENDED: "Not recommended",
}


@dataclass(frozen=True)
class SalesReliabilityPolicy:
    """Monthly sales gates. Lower WAPE is better."""

    min_observed_months: int = 24
    max_horizon_share: float = 0.25
    min_windows: int = 6
    min_baseline_win_share: float = 0.60
    max_validation_wape: float = 0.25
    max_holdout_wape: float = 0.20
    max_holdout_to_validation_ratio: float = 1.5
    not_recommended_holdout_wape: float = 0.50


@dataclass(frozen=True)
class ProductReliabilityPolicy:
    """One product's quantity forecast. Lower WAPE is better."""

    min_observed_months: int = 18
    max_missing_share: float = 0.10
    min_windows: int = 4
    min_baseline_win_share: float = 0.60
    max_validation_wape: float = 0.35
    max_holdout_wape: float = 0.35
    not_recommended_holdout_wape: float = 0.75


@dataclass(frozen=True)
class PurchaseReliabilityPolicy:
    """Purchase ranking gates. Higher average precision and lift are better."""

    min_windows: int = 8
    min_baseline_win_share: float = 0.60
    min_validation_ap_margin: float = 0.05
    min_holdout_ap_margin: float = 0.10
    min_holdout_roc_auc: float = 0.70
    min_lift_10: float = 1.50
    min_lift_20: float = 1.25
    max_calibration_error: float = 0.10
    max_positive_rate_gap: float = 0.15
    unsuitable_roc_auc: float = 0.60
    unsuitable_lift_10: float = 1.10
    unsuitable_positive_rate_gap: float = 0.25


@dataclass(frozen=True)
class ValueReliabilityPolicy:
    """Future-sales gates. Lower WAPE is better and R² is higher-better."""

    min_windows: int = 8
    min_baseline_win_share: float = 0.60
    max_zero_share: float = 0.50
    max_holdout_wape: float = 0.50
    min_holdout_r2: float = 0.30
    not_recommended_holdout_wape: float = 1.0


@dataclass(frozen=True)
class ValidationSummary:
    """Spread of chronological validation scores. Missing values stay missing."""

    metric: str
    higher_is_better: bool
    window_count: int
    mean: float | None
    median: float | None
    standard_deviation: float | None
    minimum: float | None
    maximum: float | None
    compared_windows: int
    windows_beating_baseline: int | None
    share_beating_baseline: float | None


@dataclass(frozen=True)
class ReliabilityResult:
    """One task's commercial reading of an existing model run."""

    task: str
    status: str
    selected_model: str | None
    baseline: str
    primary_metric: str
    validation_value: float | None
    holdout_value: float | None
    baseline_holdout: float | None
    validation: ValidationSummary
    limitations: tuple[str, ...]
    warnings: tuple[str, ...]
    reason: str

    @property
    def status_label(self) -> str:
        return STATUS_LABELS.get(self.status, self.status)


@dataclass(frozen=True)
class ProductReliability:
    """Reliability for one product. It does not describe the rest of the catalog."""

    product_id: str | None
    product_name: str | None
    result: ReliabilityResult


@dataclass(frozen=True)
class CatalogReliability:
    """Catalog counts plus one result per identified product."""

    status: str
    reason: str
    products: tuple[ProductReliability, ...]

    @property
    def status_label(self) -> str:
        return STATUS_LABELS.get(self.status, self.status)

    def count(self, status: str) -> int:
        return sum(item.result.status == status for item in self.products)


@dataclass(frozen=True)
class EvaluationRunSummary:
    """A compact record that later monitoring can compare across runs.

    This stage keeps the record in memory. It does not write a dataset or a
    model file to disk.
    """

    task: str
    status: str
    selected_model: str | None
    baseline: str
    primary_metric: str
    validation_mean: float | None
    holdout_value: float | None
    baseline_holdout: float | None
    window_count: int
    windows_beating_baseline: int | None
    reason: str
    limitations: tuple[str, ...]


def insufficient_result(task: str, reason: str) -> ReliabilityResult:
    """A result used when the engine did not return a forecast or a prediction."""
    summary = validation_summary((), None, metric="Unavailable", higher_is_better=False)
    return _result(task, INSUFFICIENT, None, "unavailable", "Unavailable", None, None, None, summary, [], reason)


def validation_summary(
    scores: tuple[float | None, ...] | list[float | None],
    baseline: tuple[float | None, ...] | list[float | None] | None,
    *,
    metric: str,
    higher_is_better: bool,
) -> ValidationSummary:
    """Summarise window scores. Baseline wins use only windows where both exist."""
    finite = [float(value) for value in scores if value is not None]
    compared = _paired(scores, baseline)
    wins = None if compared is None else _wins(compared, higher_is_better)
    share = None if wins is None or compared is None or not compared else wins / len(compared)
    if not finite:
        return ValidationSummary(metric, higher_is_better, 0, None, None, None, None, None, 0, wins, share)
    deviation = pstdev(finite) if len(finite) > 1 else 0.0
    return ValidationSummary(
        metric=metric,
        higher_is_better=higher_is_better,
        window_count=len(finite),
        mean=float(sum(finite) / len(finite)),
        median=float(median(finite)),
        standard_deviation=float(deviation),
        minimum=float(min(finite)),
        maximum=float(max(finite)),
        compared_windows=0 if compared is None else len(compared),
        windows_beating_baseline=wins,
        share_beating_baseline=share,
    )


def consistency_text(summary: ValidationSummary) -> str:
    """One sentence describing the validation windows that were actually stored."""
    if summary.window_count == 0 or summary.mean is None:
        return "No validation-window score was stored."
    if summary.median is None or summary.minimum is None or summary.maximum is None:
        text = (
            f"Mean {summary.mean:.3f} across {summary.window_count} windows. "
            "The spread across individual windows was not stored."
        )
    else:
        text = (
            f"Mean {summary.mean:.3f}, median {summary.median:.3f}, "
            f"range {summary.minimum:.3f} to {summary.maximum:.3f}, "
            f"across {summary.window_count} windows."
        )
    if summary.windows_beating_baseline is None:
        return text + " Baseline wins were not calculated because aligned baseline scores are absent."
    share = 0.0 if summary.share_beating_baseline is None else summary.share_beating_baseline
    return (
        text
        + f" {summary.windows_beating_baseline} of {summary.compared_windows} compared windows "
        + f"beat the baseline ({share:.0%})."
    )


def run_summary(result: ReliabilityResult) -> EvaluationRunSummary:
    """Copy the fields needed to compare this run with a later run."""
    return EvaluationRunSummary(
        task=result.task,
        status=result.status,
        selected_model=result.selected_model,
        baseline=result.baseline,
        primary_metric=result.primary_metric,
        validation_mean=result.validation.mean,
        holdout_value=result.holdout_value,
        baseline_holdout=result.baseline_holdout,
        window_count=result.validation.window_count,
        windows_beating_baseline=result.validation.windows_beating_baseline,
        reason=result.reason,
        limitations=result.limitations,
    )


def assess_monthly_forecast(
    forecast: MonthlyForecast,
    policy: SalesReliabilityPolicy | None = None,
) -> ReliabilityResult:
    """Judge a monthly sales forecast without refitting it."""
    rules = policy or SalesReliabilityPolicy()
    selected = forecast.selected_model
    selected_scores, naive_scores = _aligned_wapes(forecast, selected, "naive")
    _, seasonal_scores = _aligned_wapes(forecast, selected, "seasonal_naive")
    summary = validation_summary(selected_scores, naive_scores, metric="WAPE", higher_is_better=False)
    seasonal_summary = validation_summary(
        selected_scores, seasonal_scores, metric="WAPE", higher_is_better=False
    )
    holdout = None if forecast.final_holdout is None else forecast.final_holdout.metrics.wape.value
    naive_holdout = _named_holdout(forecast, "naive")
    seasonal_holdout = _named_holdout(forecast, "seasonal_naive")
    limitations: list[str] = []
    if forecast.history.missing_period_count and forecast.configuration.fill_missing:
        limitations.append(
            f"{forecast.history.missing_period_count} missing months were filled with zeros. "
            "A filled zero is not an observed sale."
        )
    if forecast.history.negative_sales_count:
        limitations.append(
            f"{forecast.history.negative_sales_count} monthly totals are negative and were kept."
        )
    if seasonal_holdout is None:
        limitations.append("Seasonal naive was not eligible, so the holdout was compared with naive only.")
    status, reason = _sales_status(
        rules,
        observed=forecast.history.observed_period_count,
        horizon=forecast.configuration.horizon,
        selected=selected,
        summary=summary,
        seasonal_summary=seasonal_summary,
        holdout=holdout,
        naive_holdout=naive_holdout,
        seasonal_holdout=seasonal_holdout,
        filled=bool(forecast.history.missing_period_count and forecast.configuration.fill_missing),
    )
    return _result(
        "Monthly sales forecasting",
        status,
        selected,
        "naive" if seasonal_holdout is None else "naive and seasonal naive",
        "Holdout WAPE",
        summary.mean,
        holdout,
        naive_holdout,
        summary,
        limitations,
        reason,
    )


def assess_product_catalog(
    forecast: ProductDemandForecast,
    policy: ProductReliabilityPolicy | None = None,
) -> CatalogReliability:
    """Judge every identified product separately, then summarise the catalog."""
    rules = policy or ProductReliabilityPolicy()
    scores = forecast.model_scores
    holdouts = {(item.product_id, item.product_name): item for item in forecast.holdouts}
    products = tuple(
        _product_reliability(item, scores, holdouts.get((item.product_id, item.product_name)), rules)
        for item in forecast.eligibility
    )
    forecasted = [item for item in products if item.result.selected_model is not None]
    if not forecasted:
        reason = (
            "Insufficient evidence: no product has a selected forecast. "
            f"{forecast.forecast_product_count} products were forecast and "
            f"{len(forecast.identity_conflicts)} identity-conflict records were reported. "
            "Reliability is judged per product, so this catalog status is not a score for every product."
        )
        return CatalogReliability(INSUFFICIENT, reason, products)
    counts = {status: sum(item.result.status == status for item in forecasted) for status in STATUS_LABELS}
    if counts[RELIABLE] == len(forecasted):
        status = RELIABLE
        reason = (
            f"Reliable: all {len(forecasted)} forecast products meet the product gates. "
            f"{len(products) - len(forecasted)} identified products have no forecast."
        )
    elif counts[NOT_RECOMMENDED] == len(forecasted):
        status = NOT_RECOMMENDED
        reason = (
            f"Not recommended: all {len(forecasted)} forecast products failed the product gates. "
            "One product's result does not describe the others."
        )
    else:
        status = EXPERIMENTAL
        reason = (
            f"Experimental: {counts[RELIABLE]} forecast products are reliable, "
            f"{counts[EXPERIMENTAL]} are experimental, and {counts[NOT_RECOMMENDED]} are not recommended. "
            "A reliable product forecast does not make the other products reliable."
        )
    return CatalogReliability(status, reason, products)


def assess_purchase(
    prediction: CustomerPurchasePrediction,
    policy: PurchaseReliabilityPolicy | None = None,
) -> ReliabilityResult:
    """Judge purchase ranking. F1 is not the reliability metric."""
    rules = policy or PurchaseReliabilityPolicy()
    selected = _comparison(prediction.comparison, prediction.selected_model)
    baseline = _comparison(prediction.comparison, "purchase_rate")
    summary = validation_summary(
        () if selected is None else selected.window_scores,
        None if baseline is None else baseline.window_scores,
        metric="Average precision",
        higher_is_better=True,
    )
    holdout = prediction.final_holdout
    holdout_ap = None if holdout is None else holdout.metrics.average_precision.value
    holdout_auc = None if holdout is None else holdout.metrics.roc_auc.value
    prevalence = _prevalence(holdout.actual) if holdout is not None else None
    lift_10, lift_20 = _lifts(prediction.holdout_ranking)
    calibration = None if prediction.holdout_reliability is None else prediction.holdout_reliability.calibration_error
    positive_gap = _positive_gap(prediction)
    limitations: list[str] = []
    if prevalence is not None:
        limitations.append(
            f"The holdout purchase rate is {prevalence:.1%}. "
            "Average precision for a constant purchase-rate score equals that rate."
        )
    if calibration is None:
        limitations.append("Holdout calibration error is unavailable.")
    if positive_gap is None:
        limitations.append("The validation and holdout predicted-positive rates could not both be measured.")
    status, reason = _purchase_status(
        rules,
        selected=prediction.selected_model,
        summary=summary,
        baseline_mean=None if baseline is None else baseline.primary_score,
        holdout_ap=holdout_ap,
        prevalence=prevalence,
        holdout_auc=holdout_auc,
        lift_10=lift_10,
        lift_20=lift_20,
        calibration_error=calibration,
        positive_gap=positive_gap,
    )
    return _result(
        "Customer purchase prediction",
        status,
        prediction.selected_model,
        "purchase rate",
        "Holdout average precision",
        summary.mean,
        holdout_ap,
        prevalence,
        summary,
        limitations,
        reason,
    )


def assess_future_sales(
    prediction: CustomerValuePrediction,
    policy: ValueReliabilityPolicy | None = None,
) -> ReliabilityResult:
    """Judge future-window sales. Validation wins do not override a weak holdout."""
    rules = policy or ValueReliabilityPolicy()
    selected = _comparison(prediction.comparison, prediction.selected_model)
    baseline = _comparison(prediction.comparison, "spend_rate")
    summary = validation_summary(
        () if selected is None else selected.window_scores,
        None if baseline is None else baseline.window_scores,
        metric="WAPE",
        higher_is_better=False,
    )
    holdout = None if prediction.final_holdout is None else prediction.final_holdout.metrics.wape.value
    r2 = None if prediction.final_holdout is None else prediction.final_holdout.metrics.r2.value
    zero_share = _zero_share(prediction)
    limitations: list[str] = []
    if zero_share is not None:
        limitations.append(f"{zero_share:.0%} of labelled future-sales targets are zero.")
    if prediction.negative_target_count:
        limitations.append(
            f"{prediction.negative_target_count} labelled targets are negative and remain in the original sales target."
        )
    for group in prediction.group_scores:
        if group.sample_count and group.mae is not None:
            limitations.append(
                f"Holdout {group.group} sales: {group.sample_count} customers, MAE {group.mae:.2f}, "
                f"actual {group.total_actual:.2f}, predicted {group.total_predicted:.2f}."
            )
    status, reason = _value_status(
        rules,
        selected=prediction.selected_model,
        summary=summary,
        holdout=holdout,
        baseline_holdout=prediction.baseline_holdout_wape,
        r2=r2,
        zero_share=zero_share,
    )
    return _result(
        "Future customer sales",
        status,
        prediction.selected_model,
        "spend rate",
        "Holdout WAPE",
        summary.mean,
        holdout,
        prediction.baseline_holdout_wape,
        summary,
        limitations,
        reason,
    )


def _sales_status(
    rules: SalesReliabilityPolicy,
    *,
    observed: int,
    horizon: int,
    selected: str | None,
    summary: ValidationSummary,
    seasonal_summary: ValidationSummary,
    holdout: float | None,
    naive_holdout: float | None,
    seasonal_holdout: float | None,
    filled: bool,
) -> tuple[str, str]:
    if selected is None or holdout is None:
        return (
            INSUFFICIENT,
            "Insufficient evidence: no monthly sales model was selected, so there is no holdout WAPE to judge.",
        )
    failures: list[str] = []
    if observed < rules.min_observed_months:
        failures.append(f"only {observed} observed months are available and the gate asks for {rules.min_observed_months}")
    if observed and horizon / observed > rules.max_horizon_share:
        failures.append(f"the horizon of {horizon} months is more than {rules.max_horizon_share:.0%} of the observed history")
    if summary.window_count < rules.min_windows:
        failures.append(f"{summary.window_count} validation windows are below the gate of {rules.min_windows}")
    if summary.mean is None or summary.mean > rules.max_validation_wape:
        failures.append(f"validation mean WAPE is {_fmt(summary.mean)} and the gate is {rules.max_validation_wape:.2f}")
    if holdout > rules.max_holdout_wape:
        failures.append(f"holdout WAPE is {holdout:.3f} and the gate is {rules.max_holdout_wape:.2f}")
    if summary.mean and holdout > summary.mean * rules.max_holdout_to_validation_ratio:
        failures.append("holdout WAPE is more than 1.5 times the validation mean")
    if summary.share_beating_baseline is None or summary.share_beating_baseline < rules.min_baseline_win_share:
        failures.append("the model does not beat naive WAPE on enough validation windows")
    if seasonal_summary.compared_windows and (
        seasonal_summary.share_beating_baseline is None
        or seasonal_summary.share_beating_baseline < rules.min_baseline_win_share
    ):
        failures.append("the model does not beat seasonal-naive WAPE on enough validation windows")
    if naive_holdout is None or not holdout < naive_holdout:
        failures.append(f"holdout WAPE {holdout:.3f} does not beat the naive holdout WAPE {_fmt(naive_holdout)}")
    if seasonal_holdout is not None and not holdout < seasonal_holdout:
        failures.append(
            f"holdout WAPE {holdout:.3f} does not beat the seasonal-naive holdout WAPE {seasonal_holdout:.3f}"
        )
    if filled:
        failures.append("missing months were filled, so the history is not fully observed")
    worse_than_naive = naive_holdout is not None and holdout > naive_holdout
    weak = holdout >= rules.not_recommended_holdout_wape
    if not failures:
        return (
            RELIABLE,
            f"Reliable: {selected} holdout WAPE is {holdout:.3f}, it beats the simple baselines, "
            f"and {consistency_text(summary)}",
        )
    if worse_than_naive or weak:
        return (
            NOT_RECOMMENDED,
            "Not recommended: " + "; ".join(failures) + ".",
        )
    return EXPERIMENTAL, "Experimental: " + "; ".join(failures) + "."


def _purchase_status(
    rules: PurchaseReliabilityPolicy,
    *,
    selected: str | None,
    summary: ValidationSummary,
    baseline_mean: float | None,
    holdout_ap: float | None,
    prevalence: float | None,
    holdout_auc: float | None,
    lift_10: float | None,
    lift_20: float | None,
    calibration_error: float | None,
    positive_gap: float | None,
) -> tuple[str, str]:
    if selected is None or holdout_ap is None:
        return (
            INSUFFICIENT,
            "Insufficient evidence: no purchase model was selected, or holdout average precision is undefined.",
        )
    unsuitable = (
        (holdout_auc is not None and holdout_auc < rules.unsuitable_roc_auc and (lift_10 is None or lift_10 < rules.unsuitable_lift_10))
        or (positive_gap is not None and positive_gap > rules.unsuitable_positive_rate_gap)
    )
    failures: list[str] = []
    if summary.window_count < rules.min_windows:
        failures.append(f"{summary.window_count} validation windows are below the gate of {rules.min_windows}")
    if summary.share_beating_baseline is None or summary.share_beating_baseline < rules.min_baseline_win_share:
        failures.append("average precision does not beat the purchase-rate baseline on enough validation windows")
    if baseline_mean is None or summary.mean is None or summary.mean < baseline_mean + rules.min_validation_ap_margin:
        failures.append(
            f"validation average precision {_fmt(summary.mean)} is not at least {rules.min_validation_ap_margin:.2f} "
            f"above the purchase-rate score {_fmt(baseline_mean)}"
        )
    if prevalence is None or holdout_ap < prevalence + rules.min_holdout_ap_margin:
        failures.append(
            f"holdout average precision {holdout_ap:.3f} is not at least {rules.min_holdout_ap_margin:.2f} "
            f"above the holdout purchase rate {_fmt(prevalence)}"
        )
    if holdout_auc is None or holdout_auc < rules.min_holdout_roc_auc:
        failures.append(f"holdout ROC-AUC is {_fmt(holdout_auc)} and the gate is {rules.min_holdout_roc_auc:.2f}")
    if lift_10 is None or lift_10 < rules.min_lift_10:
        failures.append(f"top-10% lift is {_fmt(lift_10)} and the gate is {rules.min_lift_10:.2f}")
    if lift_20 is None or lift_20 < rules.min_lift_20:
        failures.append(f"top-20% lift is {_fmt(lift_20)} and the gate is {rules.min_lift_20:.2f}")
    if calibration_error is None or calibration_error > rules.max_calibration_error:
        failures.append(f"holdout calibration error is {_fmt(calibration_error)} and the gate is {rules.max_calibration_error:.2f}")
    if positive_gap is None or positive_gap > rules.max_positive_rate_gap:
        failures.append(
            f"the predicted-positive rate moves by {_fmt(positive_gap)} between validation and holdout"
        )
    if not failures:
        return (
            RELIABLE,
            f"Reliable: {selected} holdout average precision is {holdout_ap:.3f}, "
            f"top-10% lift is {lift_10:.2f}, and the ranking stays ahead of the purchase-rate baseline.",
        )
    if unsuitable:
        return NOT_RECOMMENDED, "Not recommended: " + "; ".join(failures) + "."
    return EXPERIMENTAL, "Experimental: " + "; ".join(failures) + "."


def _value_status(
    rules: ValueReliabilityPolicy,
    *,
    selected: str | None,
    summary: ValidationSummary,
    holdout: float | None,
    baseline_holdout: float | None,
    r2: float | None,
    zero_share: float | None,
) -> tuple[str, str]:
    if selected is None or holdout is None:
        return (
            INSUFFICIENT,
            "Insufficient evidence: no future-sales model was selected, or holdout WAPE is undefined.",
        )
    failures: list[str] = []
    if summary.window_count < rules.min_windows:
        failures.append(f"{summary.window_count} validation windows are below the gate of {rules.min_windows}")
    if summary.share_beating_baseline is None or summary.share_beating_baseline < rules.min_baseline_win_share:
        failures.append("WAPE does not beat the spend-rate baseline on enough validation windows")
    if zero_share is None or zero_share > rules.max_zero_share:
        failures.append(f"the zero-target share is {_fmt(zero_share)} and the reliable gate is {rules.max_zero_share:.0%}")
    if holdout > rules.max_holdout_wape:
        failures.append(f"holdout WAPE is {holdout:.3f} and the gate is {rules.max_holdout_wape:.2f}")
    if r2 is None or r2 < rules.min_holdout_r2:
        failures.append(f"holdout R² is {_fmt(r2)} and the gate is {rules.min_holdout_r2:.2f}")
    if baseline_holdout is None or not holdout < baseline_holdout:
        failures.append(
            f"holdout WAPE {holdout:.3f} does not beat the spend-rate holdout WAPE {_fmt(baseline_holdout)}"
        )
    weak = holdout >= rules.not_recommended_holdout_wape or (r2 is not None and r2 < 0) or (
        baseline_holdout is not None and holdout > baseline_holdout
    )
    if not failures:
        return (
            RELIABLE,
            f"Reliable: {selected} holdout WAPE is {holdout:.3f} and R² is {r2:.3f}, "
            "ahead of the spend-rate baseline on the same holdout.",
        )
    if weak:
        return NOT_RECOMMENDED, "Not recommended: " + "; ".join(failures) + "."
    return EXPERIMENTAL, "Experimental: " + "; ".join(failures) + "."


def _product_reliability(
    eligibility: ProductEligibility,
    scores: tuple[ProductModelScore, ...],
    holdout: ProductHoldoutResult | None,
    rules: ProductReliabilityPolicy,
) -> ProductReliability:
    matched = [
        row
        for row in scores
        if row.product_id == eligibility.product_id and row.product_name == eligibility.product_name
    ]
    selected = next((row for row in matched if row.selected), None)
    naive = next((row for row in matched if row.model == "naive" and row.eligible), None)
    beats_mean = (
        selected is not None
        and naive is not None
        and selected.mean_wape is not None
        and naive.mean_wape is not None
        and selected.mean_wape < naive.mean_wape
    )
    summary = ValidationSummary(
        metric="WAPE",
        higher_is_better=False,
        window_count=0 if selected is None else selected.window_count,
        mean=None if selected is None else selected.mean_wape,
        median=None,
        standard_deviation=None,
        minimum=None,
        maximum=None,
        compared_windows=0 if naive is None or selected is None else selected.window_count,
        windows_beating_baseline=None if naive is None or selected is None else (selected.window_count if beats_mean else 0),
        share_beating_baseline=None if naive is None or selected is None else (1.0 if beats_mean else 0.0),
    )
    limitations = [eligibility.reason] if eligibility.reason else []
    if eligibility.missing_periods:
        limitations.append(f"{len(eligibility.missing_periods)} months inside the product history have no quantity.")
    if selected is not None:
        limitations.append(
            "Only the mean validation WAPE was stored for this product, so the window win share uses that mean comparison."
        )
    if holdout is None or selected is None:
        result = _result(
            "Product demand forecasting",
            INSUFFICIENT,
            None,
            "naive",
            "Holdout WAPE",
            None,
            None,
            None,
            summary,
            limitations,
            "Insufficient evidence: " + (eligibility.reason or "this product has no selected forecast."),
        )
        return ProductReliability(eligibility.product_id, eligibility.product_name, result)
    missing_share = len(eligibility.missing_periods) / eligibility.observed_months if eligibility.observed_months else 1
    failures: list[str] = []
    if eligibility.observed_months < rules.min_observed_months:
        failures.append(
            f"{eligibility.observed_months} observed months are below the gate of {rules.min_observed_months}"
        )
    if missing_share > rules.max_missing_share:
        failures.append(f"missing months are {missing_share:.0%} of the observed history")
    if selected.window_count < rules.min_windows:
        failures.append(f"{selected.window_count} validation windows are below the gate of {rules.min_windows}")
    if selected.mean_wape is None or selected.mean_wape > rules.max_validation_wape:
        failures.append(f"validation mean WAPE is {_fmt(selected.mean_wape)}")
    if holdout.wape is None or holdout.wape > rules.max_holdout_wape:
        failures.append(f"holdout WAPE is {_fmt(holdout.wape)}")
    if naive is None or selected.mean_wape is None or naive.mean_wape is None or not selected.mean_wape < naive.mean_wape:
        failures.append("validation WAPE does not beat the naive baseline")
    if holdout.naive_wape is None or holdout.wape is None or not holdout.wape < holdout.naive_wape:
        failures.append(f"holdout WAPE does not beat the naive holdout WAPE {_fmt(holdout.naive_wape)}")
    if holdout.seasonal_naive_wape is not None and (holdout.wape is None or not holdout.wape < holdout.seasonal_naive_wape):
        failures.append("holdout WAPE does not beat the seasonal-naive holdout")
    weak = holdout.wape is not None and (
        holdout.wape >= rules.not_recommended_holdout_wape
        or (holdout.naive_wape is not None and holdout.wape > holdout.naive_wape)
    )
    if not failures:
        status = RELIABLE
        reason = (
            f"Reliable: {selected.model} holdout WAPE is {holdout.wape:.3f} for this product only. "
            "This does not make another product reliable."
        )
    elif weak:
        status = NOT_RECOMMENDED
        reason = "Not recommended: " + "; ".join(failures) + "."
    else:
        status = EXPERIMENTAL
        reason = "Experimental: " + "; ".join(failures) + "."
    result = _result(
        "Product demand forecasting",
        status,
        selected.model,
        "naive",
        "Holdout WAPE",
        selected.mean_wape,
        holdout.wape,
        holdout.naive_wape,
        summary,
        limitations,
        reason,
    )
    return ProductReliability(eligibility.product_id, eligibility.product_name, result)


def _aligned_wapes(
    forecast: MonthlyForecast,
    selected: str | None,
    baseline: str,
) -> tuple[tuple[float | None, ...], tuple[float | None, ...]]:
    if selected is None:
        return (), ()
    selected_rows: dict[tuple[int, int, int], float | None] = {}
    baseline_rows: dict[tuple[int, int, int], float | None] = {}
    for row in forecast.window_scores:
        key = (row.train_end, row.test_start, row.test_stop)
        value = row.metrics.wape.value
        if row.model == selected:
            selected_rows[key] = value
        elif row.model == baseline:
            baseline_rows[key] = value
    keys = sorted(set(selected_rows) & set(baseline_rows))
    return tuple(selected_rows[key] for key in keys), tuple(baseline_rows[key] for key in keys)


def _named_holdout(forecast: MonthlyForecast, model: str) -> float | None:
    for row in forecast.reference_holdouts:
        if row.model == model:
            return row.metrics.wape.value
    return None


def _comparison(rows: tuple[object, ...], model: str | None) -> object | None:
    for row in rows:
        if getattr(row, "model", None) == model and getattr(row, "eligible", False):
            return row
    return None


def _prevalence(actual: tuple[float, ...]) -> float | None:
    if not actual:
        return None
    return float(sum(1 for value in actual if value == 1) / len(actual))


def _lifts(rows: tuple[object, ...]) -> tuple[float | None, float | None]:
    by_fraction = {getattr(row, "fraction", None): getattr(row, "lift", None) for row in rows}
    return by_fraction.get(0.1), by_fraction.get(0.2)


def _positive_gap(prediction: CustomerPurchasePrediction) -> float | None:
    reporting = next((row.predicted_positive_rate for row in prediction.threshold_comparison if row.reporting_choice), None)
    holdout = prediction.final_holdout
    if reporting is None or holdout is None or not holdout.predicted:
        return None
    holdout_rate = float(sum(holdout.predicted) / len(holdout.predicted))
    return abs(reporting - holdout_rate)


def _zero_share(prediction: CustomerValuePrediction) -> float | None:
    summary = prediction.target_summary
    if summary is None or not summary.sample_count:
        return None
    return summary.zero_count / summary.sample_count


def _paired(
    scores: tuple[float | None, ...] | list[float | None],
    baseline: tuple[float | None, ...] | list[float | None] | None,
) -> list[tuple[float, float]] | None:
    if baseline is None:
        return None
    return [
        (float(left), float(right))
        for left, right in zip(scores, baseline, strict=False)
        if left is not None and right is not None
    ]


def _wins(pairs: list[tuple[float, float]], higher_is_better: bool) -> int:
    if higher_is_better:
        return sum(left > right for left, right in pairs)
    return sum(left < right for left, right in pairs)


def _result(
    task: str,
    status: str,
    selected: str | None,
    baseline: str,
    metric: str,
    validation_value: float | None,
    holdout_value: float | None,
    baseline_holdout: float | None,
    summary: ValidationSummary,
    limitations: list[str] | tuple[str, ...],
    reason: str,
) -> ReliabilityResult:
    return ReliabilityResult(
        task=task,
        status=status,
        selected_model=selected,
        baseline=baseline,
        primary_metric=metric,
        validation_value=validation_value,
        holdout_value=holdout_value,
        baseline_holdout=baseline_holdout,
        validation=summary,
        limitations=tuple(limitations),
        warnings=tuple(item for item in limitations if item),
        reason=reason,
    )


def _fmt(value: float | None) -> str:
    if value is None:
        return "unavailable"
    return f"{value:.3f}"
