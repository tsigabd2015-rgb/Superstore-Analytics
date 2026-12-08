"""Customer purchase and future-window sales models.

Both models score chronological snapshots. A snapshot enters a training set
only after its outcome window has ended, and the latest labelled snapshot is
held out of model selection. Scaling is fit on that training set only.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import date
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import confusion_matrix
from sklearn.preprocessing import StandardScaler

from src.predictive.advanced_models import (
    BOOSTED_CLASSIFIERS,
    BOOSTED_REGRESSORS,
    availability_note,
    available_classifiers,
    available_regressors,
    fit_classifier,
    fit_regressor,
    package_availability,
    predict_probabilities,
    predict_regressor,
    select_classifier_parameters,
    select_regressor_parameters,
)
from src.predictive.customer_reliability import (
    platt_scale,
    probability_reliability,
    ranking_assessments,
    reporting_threshold,
    threshold_comparison,
)
from src.predictive.config import PredictiveBudget
from src.predictive.customer_snapshots import METHODOLOGY, CustomerSnapshotBuild, build_customer_snapshots
from src.predictive.evaluation import evaluate_classification, evaluate_regression
from src.predictive.types import (
    ClassificationEvaluation,
    CustomerCohortScore,
    CustomerHoldout,
    CustomerModelComparison,
    CustomerPurchasePrediction,
    CustomerSnapshotConfiguration,
    CustomerValuePrediction,
    MetricValue,
    ProbabilityReliability,
    PurchaseClassBalance,
    RankingAssessment,
    RegressionEvaluation,
    SalesGroupScore,
    ThresholdAssessment,
    ValueTargetSummary,
)

PURCHASE_MODELS = ("purchase_rate", "logistic_regression", "random_forest")
VALUE_MODELS = ("spend_rate", "ridge", "random_forest", "two_stage")
_VALUE_CORE = ("spend_rate", "ridge", "random_forest")


def _purchase_candidates() -> tuple[str, ...]:
    return (*PURCHASE_MODELS, *available_classifiers())


def _value_core_candidates() -> tuple[str, ...]:
    return (*_VALUE_CORE, *available_regressors())


def _value_candidates() -> tuple[str, ...]:
    return (*_value_core_candidates(), "two_stage")
_LOGISTIC_MIN_ROWS = 20
_RIDGE_MIN_ROWS = 20
_FOREST_MIN_ROWS = 40
_TIE_DECIMALS = 8
_PURCHASE_COLUMNS = (
    "customer_id",
    "observation_date",
    "predicted_purchase_probability",
    "predicted_purchase_class",
    "selected_model",
    "horizon_days",
    "missing_feature_count",
)
_VALUE_COLUMNS = (
    "customer_id",
    "observation_date",
    "predicted_future_sales",
    "selected_model",
    "horizon_days",
    "missing_feature_count",
)


def predict_customer_purchase(
    frame: pd.DataFrame,
    *,
    observation_days: int = 180,
    horizon_days: int = 90,
    snapshot_frequency: str = "month",
    min_history_days: int = 0,
    min_prior_orders: int = 1,
    min_train_snapshots: int = 3,
    customer_ids: object | None = None,
    snapshot_build: CustomerSnapshotBuild | None = None,
    budget: PredictiveBudget | None = None,
    progress: Callable[[str], None] | None = None,
) -> CustomerPurchasePrediction:
    """Predict whether each customer orders again inside a future window.

    Args:
        frame: Canonical order lines. The object is not modified.
        observation_days: Days of history used as features. The default is 180.
        horizon_days: Days after the observation date that define the purchase.
            The default is 90.
        snapshot_frequency: Monthly observation dates.
        min_history_days: Minimum age of the first prior order. The default is 0.
        min_prior_orders: Prior orders required before a snapshot is eligible.
        min_train_snapshots: Snapshot dates required in training before a later
            date can validate or hold out a model.
        customer_ids: Optional subset. ``None`` uses every identified customer.

    Returns:
        Future purchase probabilities, candidate scores, and one holdout.
        The status is ``prediction`` when a model is selected,
        ``single_class`` when earlier windows do not contain both classes, and
        ``insufficient_history`` when the snapshot calendar is too short.

    Raises:
        PredictiveDataError: The customer fields or window settings are unusable.
    """
    build = _reuse_or_build(
        frame,
        snapshot_build,
        observation_days=observation_days,
        horizon_days=horizon_days,
        snapshot_frequency=snapshot_frequency,
        min_history_days=min_history_days,
        min_prior_orders=min_prior_orders,
        min_train_snapshots=min_train_snapshots,
        customer_ids=customer_ids,
    )
    return _predict_purchase(build, budget=budget or PredictiveBudget(), progress=progress)


def predict_future_customer_value(
    frame: pd.DataFrame,
    *,
    observation_days: int = 180,
    horizon_days: int = 90,
    snapshot_frequency: str = "month",
    min_history_days: int = 0,
    min_prior_orders: int = 1,
    min_train_snapshots: int = 3,
    customer_ids: object | None = None,
    snapshot_build: CustomerSnapshotBuild | None = None,
    budget: PredictiveBudget | None = None,
    progress: Callable[[str], None] | None = None,
) -> CustomerValuePrediction:
    """Predict each customer's sales inside a future window.

    The target is the sum of unambiguous order sales in that window. A
    complete window with no order is a real zero. Profit is not the target.

    Args:
        frame: Canonical order lines. The object is not modified.
        observation_days: Days of history used as features. The default is 180.
        horizon_days: Days of future sales to predict. The default is 90.
        snapshot_frequency: Monthly observation dates.
        min_history_days: Minimum age of the first prior order. The default is 0.
        min_prior_orders: Prior orders required before a snapshot is eligible.
        min_train_snapshots: Snapshot dates required in training.
        customer_ids: Optional subset. ``None`` uses every identified customer.

    Returns:
        Future sales predictions, candidate scores, and one holdout.
        ``status`` is ``prediction`` or ``insufficient_history``.

    Raises:
        PredictiveDataError: The customer fields or window settings are unusable.
    """
    build = _reuse_or_build(
        frame,
        snapshot_build,
        observation_days=observation_days,
        horizon_days=horizon_days,
        snapshot_frequency=snapshot_frequency,
        min_history_days=min_history_days,
        min_prior_orders=min_prior_orders,
        min_train_snapshots=min_train_snapshots,
        customer_ids=customer_ids,
    )
    return _predict_value(build, budget=budget or PredictiveBudget(), progress=progress)


def _reuse_or_build(
    frame: pd.DataFrame,
    snapshot_build: CustomerSnapshotBuild | None,
    **settings: object,
) -> CustomerSnapshotBuild:
    """Reuse a snapshot build when its windows match. The caller frame is not modified."""
    if snapshot_build is not None:
        config = snapshot_build.configuration
        same = (
            config.observation_days == settings["observation_days"]
            and config.horizon_days == settings["horizon_days"]
            and config.snapshot_frequency == settings["snapshot_frequency"]
            and config.min_history_days == settings["min_history_days"]
            and config.min_prior_orders == settings["min_prior_orders"]
            and config.min_train_snapshots == settings["min_train_snapshots"]
        )
        if same:
            return snapshot_build
    return build_customer_snapshots(frame, **settings)  # type: ignore[arg-type]


def _predict_purchase(
    build: object,
    budget: PredictiveBudget | None = None,
    progress: Callable[[str], None] | None = None,
) -> CustomerPurchasePrediction:
    plan = _plan(build)
    rules = budget or PredictiveBudget()
    warnings = _purchase_warnings()
    balance = _class_balance(build.snapshots, plan)
    if plan is None:
        return CustomerPurchasePrediction(
            status="insufficient_history",
            configuration=build.configuration,
            quality=build.quality,
            methodology=METHODOLOGY,
            class_balance=balance,
            predictions=_empty_predictions(_PURCHASE_COLUMNS),
            comparison=(),
            selected_model=None,
            selection_reason="There are not enough complete snapshot dates to select a model and keep a final holdout.",
            final_holdout=None,
            prediction_date=_prediction_date(build),
            validation_dates=(),
            holdout_training_dates=(),
            embargoed_dates=(),
            feature_columns=build.feature_columns,
            warnings=warnings,
        )
    comparison, selected, reason, choice = _select_purchase(build, plan, rules, progress)
    if _budget_incomplete(comparison):
        warnings = warnings + (
            "The fitting time budget stopped purchase comparison before every candidate ran. "
            "This run is incomplete.",
        )
    if selected is None:
        return CustomerPurchasePrediction(
            status="single_class",
            configuration=build.configuration,
            quality=build.quality,
            methodology=METHODOLOGY,
            class_balance=balance,
            predictions=_empty_predictions(_PURCHASE_COLUMNS),
            comparison=comparison,
            selected_model=None,
            selection_reason=reason,
            final_holdout=None,
            prediction_date=_prediction_date(build),
            validation_dates=plan.validation_dates,
            holdout_training_dates=_date_tuple(plan.holdout_training_dates),
            embargoed_dates=_date_tuple(plan.embargoed_dates),
            feature_columns=build.feature_columns,
            warnings=warnings,
        )
    holdout, holdout_calibrated = _purchase_holdout(build, plan, selected, choice.threshold, choice.use_calibration)
    predictions = _purchase_future(build, plan, selected, choice.threshold, choice.use_calibration)
    holdout_reliability = None
    holdout_ranking: tuple[RankingAssessment, ...] = ()
    if holdout.probabilities is not None:
        holdout_reliability = probability_reliability(
            holdout.actual,
            holdout.probabilities,
            calibrated=holdout_calibrated,
        )
        holdout_ranking = ranking_assessments(holdout.actual, holdout.probabilities, holdout.customer_ids)
    return CustomerPurchasePrediction(
        status="prediction",
        configuration=build.configuration,
        quality=build.quality,
        methodology=METHODOLOGY,
        class_balance=balance,
        predictions=predictions,
        comparison=comparison,
        selected_model=selected,
        selection_reason=reason,
        final_holdout=holdout,
        prediction_date=_prediction_date(build),
        validation_dates=plan.validation_dates,
        holdout_training_dates=_date_tuple(plan.holdout_training_dates),
        embargoed_dates=_date_tuple(plan.embargoed_dates),
        feature_columns=build.feature_columns,
        warnings=warnings,
        decision_threshold=choice.threshold,
        reporting_f1=choice.reporting_f1,
        threshold_comparison=choice.rows,
        validation_reliability=choice.reliability,
        holdout_reliability=holdout_reliability,
        validation_ranking=choice.ranking,
        holdout_ranking=holdout_ranking,
    )


def _predict_value(
    build: object,
    budget: PredictiveBudget | None = None,
    progress: Callable[[str], None] | None = None,
) -> CustomerValuePrediction:
    plan = _plan(build)
    rules = budget or PredictiveBudget()
    usable = _finite_targets(build.snapshots)
    summary = _value_summary(build.snapshots, usable)
    warnings = _value_warnings()
    if plan is None or usable.empty:
        reason = "There are not enough complete snapshot dates to select a model and keep a final holdout."
        if plan is not None and usable.empty:
            reason = "Future sales targets are missing, so no value model is selected."
        return CustomerValuePrediction(
            status="insufficient_history",
            configuration=build.configuration,
            quality=build.quality,
            methodology=METHODOLOGY,
            target_summary=summary,
            predictions=_empty_predictions(_VALUE_COLUMNS),
            comparison=(),
            selected_model=None,
            selection_reason=reason,
            final_holdout=None,
            prediction_date=_prediction_date(build),
            validation_dates=() if plan is None else plan.validation_dates,
            holdout_training_dates=() if plan is None else _date_tuple(plan.holdout_training_dates),
            embargoed_dates=() if plan is None else _date_tuple(plan.embargoed_dates),
            feature_columns=build.feature_columns,
            warnings=warnings,
        )
    comparison, selected, reason, value_choice = _select_value(build, plan, usable, rules, progress)
    if _budget_incomplete(comparison):
        warnings = warnings + (
            "The fitting time budget stopped future-sales comparison before every candidate ran. "
            "This run is incomplete.",
        )
    if selected is None:
        return CustomerValuePrediction(
            status="insufficient_history",
            configuration=build.configuration,
            quality=build.quality,
            methodology=METHODOLOGY,
            target_summary=summary,
            predictions=_empty_predictions(_VALUE_COLUMNS),
            comparison=comparison,
            selected_model=None,
            selection_reason=reason,
            final_holdout=None,
            prediction_date=_prediction_date(build),
            validation_dates=plan.validation_dates,
            holdout_training_dates=_date_tuple(plan.holdout_training_dates),
            embargoed_dates=_date_tuple(plan.embargoed_dates),
            feature_columns=build.feature_columns,
            warnings=warnings,
        )
    holdout = _value_holdout(build, plan, usable, selected)
    baseline_holdout_wape = _spend_rate_holdout_wape(build, plan, usable)
    predictions = _value_future(build, plan, usable, selected)
    actual = np.asarray(holdout.actual, dtype=float)
    predicted = np.asarray(holdout.predicted, dtype=float)
    return CustomerValuePrediction(
        status="prediction",
        configuration=build.configuration,
        quality=build.quality,
        methodology=METHODOLOGY,
        target_summary=summary,
        predictions=predictions,
        comparison=comparison,
        selected_model=selected,
        selection_reason=reason,
        final_holdout=holdout,
        prediction_date=_prediction_date(build),
        validation_dates=plan.validation_dates,
        holdout_training_dates=_date_tuple(plan.holdout_training_dates),
        embargoed_dates=_date_tuple(plan.embargoed_dates),
        feature_columns=build.feature_columns,
        warnings=warnings,
        baseline_model="spend_rate",
        baseline_score=value_choice.baseline_score,
        beats_baseline=value_choice.beats_baseline,
        group_scores=_sales_groups(actual, predicted),
        negative_target_count=int((pd.to_numeric(usable["future_sales"], errors="coerce") < 0).sum()),
        two_stage_note=value_choice.note,
        baseline_holdout_wape=baseline_holdout_wape,
    )


class _Window:
    def __init__(self, train_dates: tuple[pd.Timestamp, ...], test_date: pd.Timestamp) -> None:
        self.train_dates = train_dates
        self.test_date = test_date


class _Plan:
    def __init__(
        self,
        windows: tuple[_Window, ...],
        holdout_date: pd.Timestamp,
        holdout_training_dates: tuple[pd.Timestamp, ...],
        embargoed_dates: tuple[pd.Timestamp, ...],
    ) -> None:
        self.windows = windows
        self.holdout_date = holdout_date
        self.holdout_training_dates = holdout_training_dates
        self.embargoed_dates = embargoed_dates

    @property
    def validation_dates(self) -> tuple[date, ...]:
        return tuple(_as_date(window.test_date) for window in self.windows)


def _plan(build: object) -> _Plan | None:
    snapshots = build.snapshots
    if snapshots.empty:
        return None
    dates = _unique_dates(snapshots["observation_date"])
    if len(dates) < 2:
        return None
    holdout = dates[-1]
    horizon = pd.offsets.DateOffset(days=build.configuration.horizon_days)
    windows: list[_Window] = []
    for test_date in dates[:-1]:
        train_dates = tuple(stamp for stamp in dates if stamp + horizon <= test_date)
        if len(train_dates) >= build.configuration.min_train_snapshots:
            windows.append(_Window(train_dates, test_date))
    if not windows:
        return None
    holdout_training = tuple(stamp for stamp in dates if stamp + horizon <= holdout)
    if len(holdout_training) < build.configuration.min_train_snapshots:
        return None
    embargoed = tuple(stamp for stamp in dates[:-1] if stamp not in set(holdout_training))
    return _Plan(tuple(windows), holdout, holdout_training, embargoed)


class _StoredScores:
    def __init__(
        self,
        actual: np.ndarray,
        raw: np.ndarray,
        calibrated: np.ndarray,
        customer_ids: np.ndarray,
        calibration_mask: np.ndarray,
    ) -> None:
        self.actual = actual
        self.raw = raw
        self.calibrated = calibrated
        self.customer_ids = customer_ids
        self.calibration_mask = calibration_mask


class _PurchaseChoice:
    def __init__(
        self,
        threshold: float,
        rows: tuple[ThresholdAssessment, ...],
        reporting_f1: float | None,
        reliability: ProbabilityReliability | None,
        ranking: tuple[RankingAssessment, ...],
        use_calibration: bool,
    ) -> None:
        self.threshold = threshold
        self.rows = rows
        self.reporting_f1 = reporting_f1
        self.reliability = reliability
        self.ranking = ranking
        self.use_calibration = use_calibration


class _ValueChoice:
    def __init__(self, baseline_score: float | None, beats_baseline: bool, note: str) -> None:
        self.baseline_score = baseline_score
        self.beats_baseline = beats_baseline
        self.note = note


def _empty_purchase_choice() -> _PurchaseChoice:
    return _PurchaseChoice(0.5, (), None, None, (), False)


def _purchase_choice(stored: _StoredScores) -> _PurchaseChoice:
    """Choose calibration and the reporting threshold from validation scores only."""
    raw_score = probability_reliability(stored.actual, stored.raw, calibrated=False)
    use_calibration = False
    probabilities = stored.raw
    reliability = raw_score
    mask = stored.calibration_mask.astype(bool)
    if bool(mask.any()):
        raw_part = probability_reliability(stored.actual[mask], stored.raw[mask], calibrated=False)
        calibrated_part = probability_reliability(stored.actual[mask], stored.calibrated[mask], calibrated=True)
        if (
            raw_part.brier is not None
            and calibrated_part.brier is not None
            and calibrated_part.brier < raw_part.brier
        ):
            use_calibration = True
            probabilities = stored.calibrated
            reliability = probability_reliability(stored.actual, stored.calibrated, calibrated=True)
    rows = threshold_comparison(stored.actual, probabilities)
    threshold = reporting_threshold(rows)
    reporting_f1 = next((row.f1 for row in rows if row.reporting_choice), None)
    return _PurchaseChoice(
        threshold,
        rows,
        reporting_f1,
        reliability,
        ranking_assessments(stored.actual, probabilities, stored.customer_ids),
        use_calibration,
    )


def _select_purchase(
    build: object,
    plan: _Plan,
    budget: PredictiveBudget | None = None,
    progress: Callable[[str], None] | None = None,
) -> tuple[tuple[CustomerModelComparison, ...], str | None, str, _PurchaseChoice]:
    longest = _slice_dates(build.snapshots, plan.windows[-1].train_dates)
    rules = budget or PredictiveBudget()
    candidates = _purchase_candidates()
    eligible = [
        model
        for model in candidates
        if model not in _advanced_names(rules) and _purchase_ready(model, longest, build.feature_columns)
    ]
    shared = tuple(
        window
        for window in plan.windows
        if all(_purchase_ready(model, _slice_dates(build.snapshots, window.train_dates), build.feature_columns) for model in eligible)
    )
    comparison: list[CustomerModelComparison] = []
    scores: dict[str, float] = {}
    stored: dict[str, _StoredScores] = {}
    evaluated = 0
    run_started = time.perf_counter()
    for model in candidates:
        started = time.perf_counter()
        skip = _candidate_skip(model, rules, evaluated, run_started)
        if skip is not None:
            comparison.append(_skipped_purchase(model, skip))
            continue
        if model not in eligible or not shared:
            comparison.append(_excluded_purchase(model, longest, build.feature_columns))
            continue
        evaluated += 1
        if progress is not None:
            progress(f"Fitting {model} for purchase prediction.")
        actual_parts: list[np.ndarray] = []
        predicted_parts: list[np.ndarray] = []
        raw_parts: list[np.ndarray] = []
        calibrated_parts: list[np.ndarray] = []
        id_parts: list[np.ndarray] = []
        mask_parts: list[np.ndarray] = []
        window_scores: list[float] = []
        failed: str | None = None
        for window in shared:
            train = _slice_dates(build.snapshots, window.train_dates)
            test = _slice_dates(build.snapshots, (window.test_date,))
            try:
                raw, labels, _ = _predict_purchase_model(
                    model, train, test, build, threshold=0.5, calibrate=False, budget=rules
                )
                calibrated = raw
                did_calibrate = False
                _, calibration_rows = _calibration_split(train)
                if model != "purchase_rate" and calibration_rows is not None:
                    calibrated, _, did_calibrate = _predict_purchase_model(
                        model,
                        train,
                        test,
                        build,
                        threshold=0.5,
                    calibrate=True,
                    budget=rules,
                )
            except Exception as exc:
                failed = f"{model} failed: {exc.__class__.__name__}: {exc}"
                break
            actual = test["purchased"].to_numpy(dtype=int)
            if len(set(actual.tolist())) < 2:
                continue
            metrics = _classification_metrics(actual, labels, raw)
            if metrics.average_precision.value is None:
                continue
            window_scores.append(metrics.average_precision.value)
            actual_parts.append(actual)
            predicted_parts.append(labels)
            raw_parts.append(raw)
            calibrated_parts.append(calibrated)
            id_parts.append(test["customer_id"].astype(str).to_numpy())
            mask_parts.append(np.repeat(did_calibrate, len(actual)))
        if failed is not None:
            comparison.append(_skipped_purchase(model, failed))
            continue
        if not window_scores:
            comparison.append(
                CustomerModelComparison(
                    model=model,
                    eligible=False,
                    window_count=0,
                    metrics=None,
                    primary_metric="Average precision",
                    primary_score=None,
                    confusion=None,
                    exclusion_reason="Earlier validation dates contain one purchase class, so average precision is not used.",
                )
            )
            continue
        pooled_actual = np.concatenate(actual_parts)
        pooled_predicted = np.concatenate(predicted_parts)
        pooled_raw = np.concatenate(raw_parts)
        pooled_calibrated = np.concatenate(calibrated_parts)
        pooled = _classification_metrics(pooled_actual, pooled_predicted, pooled_raw)
        primary = float(np.mean(window_scores))
        scores[model] = primary
        stored[model] = _StoredScores(
            pooled_actual,
            pooled_raw,
            pooled_calibrated,
            np.concatenate(id_parts),
            np.concatenate(mask_parts),
        )
        comparison.append(
            CustomerModelComparison(
                model=model,
                eligible=True,
                window_count=len(window_scores),
                metrics=pooled,
                primary_metric="Average precision",
                primary_score=primary,
                confusion=_confusion(pooled_actual, pooled_predicted),
                exclusion_reason=None,
                window_scores=tuple(window_scores),
                fit_seconds=time.perf_counter() - started,
            )
        )
    selected = _choose(scores, candidates, higher=True)
    if selected is None:
        return tuple(comparison), None, (
            "No purchase model is selected. Earlier snapshot dates do not contain both classes, "
            "so the holdout is not used to create a score."
        ), _empty_purchase_choice()
    choice = _purchase_choice(stored[selected])
    reason = (
        f"{selected} has the highest mean average precision, {scores[selected]:.6f}, "
        f"on {next(item.window_count for item in comparison if item.model == selected)} earlier snapshot dates. "
        "Equal scores keep the simpler model. Average precision asks whether higher scores belong to customers who purchase. "
        "The displayed class uses a separate threshold chosen on those same earlier dates. "
        "The final holdout was not used to select the model or the threshold."
    )
    return tuple(comparison), selected, reason, choice


def _select_value(
    build: object,
    plan: _Plan,
    usable: pd.DataFrame,
    budget: PredictiveBudget | None = None,
    progress: Callable[[str], None] | None = None,
) -> tuple[tuple[CustomerModelComparison, ...], str | None, str, _ValueChoice]:
    longest = _slice_dates(usable, plan.windows[-1].train_dates)
    rules = budget or PredictiveBudget()
    core = _value_core_candidates()
    eligible = [
        model
        for model in core
        if model not in _advanced_names(rules) and _value_ready(model, longest, build.feature_columns)
    ]
    shared = tuple(
        window
        for window in plan.windows
        if all(_value_ready(model, _slice_dates(usable, window.train_dates), build.feature_columns) for model in eligible)
    )
    comparison: list[CustomerModelComparison] = []
    wape_scores: dict[str, float] = {}
    mae_scores: dict[str, float] = {}
    window_wapes: dict[str, list[float | None]] = {}
    evaluated = 0
    run_started = time.perf_counter()
    for model in core:
        started = time.perf_counter()
        skip = _candidate_skip(model, rules, evaluated, run_started)
        if skip is not None:
            comparison.append(_skipped_value(model, skip))
            continue
        if model not in eligible or not shared:
            comparison.append(_excluded_value(model, longest, build.feature_columns))
            continue
        evaluated += 1
        if progress is not None:
            progress(f"Fitting {model} for future sales prediction.")
        try:
            record = _score_value_model(build, usable, shared, model, rules)
        except Exception as exc:
            comparison.append(_skipped_value(model, f"{model} failed: {exc.__class__.__name__}: {exc}"))
            continue
        if record is None:
            comparison.append(_excluded_value(model, longest, build.feature_columns))
            continue
        pooled, wape, mae, wapes = record
        if wape is not None:
            wape_scores[model] = wape
        mae_scores[model] = mae
        window_wapes[model] = wapes
        comparison.append(
            CustomerModelComparison(
                model=model,
                eligible=True,
                window_count=len(wapes),
                metrics=pooled,
                primary_metric="WAPE" if wape is not None else "MAE",
                primary_score=wape if wape is not None else mae,
                confusion=None,
                exclusion_reason=None,
                window_scores=tuple(wapes),
                fit_seconds=time.perf_counter() - started,
            )
        )
    two_stage_note = _two_stage_note(usable)
    two_stage_started = time.perf_counter()
    two_stage_record = _score_two_stage(build, usable, shared)
    if two_stage_record is None:
        comparison.append(
            CustomerModelComparison(
                model="two_stage",
                eligible=False,
                window_count=0,
                metrics=None,
                primary_metric="WAPE",
                primary_score=None,
                confusion=None,
                exclusion_reason="The two-stage model needs at least 20 training rows and 20 rows with future sales above zero on a shared window.",
            )
        )
    else:
        pooled, wape, mae, wapes = two_stage_record
        if wape is not None:
            wape_scores["two_stage"] = wape
        mae_scores["two_stage"] = mae
        window_wapes["two_stage"] = wapes
        comparison.append(
            CustomerModelComparison(
                model="two_stage",
                eligible=True,
                window_count=sum(value is not None for value in wapes),
                metrics=pooled,
                primary_metric="WAPE" if wape is not None else "MAE",
                primary_score=wape if wape is not None else mae,
                confusion=None,
                exclusion_reason=None,
                window_scores=tuple(wapes),
                fit_seconds=time.perf_counter() - two_stage_started,
            )
        )
    metric_name = "WAPE" if wape_scores else "MAE"
    score_map = wape_scores if wape_scores else mae_scores
    if not score_map:
        return tuple(comparison), None, "No value model has a defined selection score on the earlier snapshot dates.", _ValueChoice(None, False, two_stage_note)
    selected, beats = _select_value_model(score_map, window_wapes)
    baseline_score = score_map.get("spend_rate")
    if selected is None:
        return tuple(comparison), None, "No value model has a defined selection score on the earlier snapshot dates.", _ValueChoice(baseline_score, False, two_stage_note)
    if beats:
        reason = (
            f"{selected} has a lower mean {metric_name}, {score_map[selected]:.6f}, than the spend-rate baseline "
            f"and it is lower on at least half of the earlier snapshot dates. "
            "The final holdout was not used to select the model."
        )
    else:
        reason = (
            f"spend_rate is retained. Its mean {metric_name} is {score_map[selected]:.6f}. "
            "Ridge, the random forest, and the two-stage model are used only when one of them has a lower mean score "
            "and is lower on at least half of the earlier snapshot dates. "
            "The final holdout was not used to select the model."
        )
    return tuple(comparison), selected, reason, _ValueChoice(baseline_score, beats, two_stage_note)


def _score_value_model(
    build: object,
    usable: pd.DataFrame,
    shared: tuple[object, ...],
    model: str,
    budget: PredictiveBudget | None = None,
) -> tuple[RegressionEvaluation, float | None, float, list[float | None]] | None:
    actual_parts: list[np.ndarray] = []
    predicted_parts: list[np.ndarray] = []
    wapes: list[float | None] = []
    maes: list[float] = []
    for window in shared:
        train = _slice_dates(usable, window.train_dates)
        test = _slice_dates(usable, (window.test_date,))
        if test.empty or train.empty:
            wapes.append(None)
            continue
        predicted = _predict_value_model(model, train, test, build, budget=budget)
        actual = test["future_sales"].to_numpy(dtype=float)
        metrics = evaluate_regression(actual, predicted)
        wapes.append(metrics.wape.value)
        maes.append(metrics.mae.value)
        actual_parts.append(actual)
        predicted_parts.append(predicted)
    if not maes:
        return None
    defined = [value for value in wapes if value is not None]
    wape = float(np.mean(defined)) if defined else None
    return evaluate_regression(np.concatenate(actual_parts), np.concatenate(predicted_parts)), wape, float(np.mean(maes)), wapes


def _score_two_stage(
    build: object,
    usable: pd.DataFrame,
    shared: tuple[object, ...],
) -> tuple[RegressionEvaluation, float | None, float, list[float | None]] | None:
    actual_parts: list[np.ndarray] = []
    predicted_parts: list[np.ndarray] = []
    wapes: list[float | None] = []
    maes: list[float] = []
    for window in shared:
        train = _slice_dates(usable, window.train_dates)
        test = _slice_dates(usable, (window.test_date,))
        if test.empty or train.empty or not _two_stage_ready(train, build.feature_columns):
            wapes.append(None)
            continue
        predicted = _predict_value_model("two_stage", train, test, build)
        actual = test["future_sales"].to_numpy(dtype=float)
        metrics = evaluate_regression(actual, predicted)
        wapes.append(metrics.wape.value)
        maes.append(metrics.mae.value)
        actual_parts.append(actual)
        predicted_parts.append(predicted)
    if not maes:
        return None
    defined = [value for value in wapes if value is not None]
    wape = float(np.mean(defined)) if defined else None
    pooled = evaluate_regression(np.concatenate(actual_parts), np.concatenate(predicted_parts))
    return pooled, wape, float(np.mean(maes)), wapes


def _select_value_model(
    score_map: dict[str, float],
    window_wapes: dict[str, list[float | None]],
) -> tuple[str | None, bool]:
    if "spend_rate" not in score_map:
        return _choose(score_map, _value_candidates(), higher=False), False
    contenders: dict[str, float] = {}
    for model in score_map:
        if model == "spend_rate":
            continue
        if _consistently_better(window_wapes.get(model, []), window_wapes.get("spend_rate", [])):
            contenders[model] = score_map[model]
    if not contenders:
        return "spend_rate", False
    return _choose(contenders, _value_candidates(), higher=False), True


def _consistently_better(challenger: list[float | None], baseline: list[float | None]) -> bool:
    pairs = [(left, right) for left, right in zip(challenger, baseline, strict=False) if left is not None and right is not None]
    defined_baseline = [value for value in baseline if value is not None]
    if not pairs or len(pairs) * 2 < len(defined_baseline):
        return False
    wins = sum(left < right for left, right in pairs)
    challenger_mean = float(np.mean([left for left, _ in pairs]))
    baseline_mean = float(np.mean([right for _, right in pairs]))
    return wins * 2 >= len(pairs) and challenger_mean < baseline_mean


def _two_stage_note(usable: pd.DataFrame) -> str:
    sales = pd.to_numeric(usable["future_sales"], errors="coerce")
    negative = int((sales < 0).sum())
    positive = int((sales > 0).sum())
    return (
        "Expected future sales combine the probability of future sales above zero with the expected sales on those rows. "
        f"{positive} labelled rows have future sales above zero and {negative} have negative future sales. "
        "Negative rows stay in the original target and in the non-positive average. They are not deleted."
    )


def _sales_groups(actual: np.ndarray, predicted: np.ndarray) -> tuple[SalesGroupScore, ...]:
    scores: list[SalesGroupScore] = []
    for name, mask in (
        ("zero", np.isclose(actual, 0)),
        ("positive", actual > 0),
        ("negative", actual < 0),
    ):
        if not bool(mask.any()):
            scores.append(SalesGroupScore(name, 0, None, None, None))
            continue
        error = np.abs(actual[mask] - predicted[mask])
        scores.append(
            SalesGroupScore(
                name,
                int(mask.sum()),
                float(error.mean()),
                float(actual[mask].sum()),
                float(predicted[mask].sum()),
            )
        )
    return tuple(scores)


def _purchase_holdout(
    build: object,
    plan: _Plan,
    model: str,
    threshold: float,
    calibrate: bool,
) -> tuple[CustomerHoldout, bool]:
    train = _slice_dates(build.snapshots, plan.holdout_training_dates)
    test = _slice_dates(build.snapshots, (plan.holdout_date,))
    probabilities, labels, calibrated = _predict_purchase_model(
        model, train, test, build, threshold=threshold, calibrate=calibrate
    )
    actual = test["purchased"].to_numpy(dtype=int)
    seen_mask = test["customer_id"].isin(set(train["customer_id"])).to_numpy()
    confusion = _confusion(actual, labels)
    return CustomerHoldout(
        model=model,
        observation_date=_as_date(plan.holdout_date),
        sample_count=int(len(test)),
        customer_ids=tuple(test["customer_id"].astype(str)),
        actual=tuple(float(value) for value in actual),
        predicted=tuple(float(value) for value in labels),
        probabilities=tuple(float(value) for value in probabilities),
        metrics=_classification_metrics(actual, labels, probabilities),
        confusion=confusion,
        false_positive_count=None if confusion is None else confusion[1],
        false_negative_count=None if confusion is None else confusion[2],
        seen_customers=_purchase_cohort("seen", actual, labels, probabilities, seen_mask),
        new_customers=_purchase_cohort("new", actual, labels, probabilities, ~seen_mask),
        note=(
            "The final holdout was scored once after model selection. "
            "A false positive is a customer predicted to purchase who does not. "
            "A false negative is a customer who purchases and was predicted not to. "
            f"The predicted class uses threshold {threshold:.1f}, chosen on earlier validation dates."
        ),
    ), calibrated


def _spend_rate_holdout_wape(build: object, plan: _Plan, usable: pd.DataFrame) -> float | None:
    """Score the spend-rate baseline once on the holdout. Selection does not use this score."""
    train = _slice_dates(usable, plan.holdout_training_dates)
    test = _slice_dates(usable, (plan.holdout_date,))
    if train.empty or test.empty:
        return None
    predicted = _predict_value_model("spend_rate", train, test, build)
    actual = test["future_sales"].to_numpy(dtype=float)
    return evaluate_regression(actual, predicted).wape.value


def _value_holdout(build: object, plan: _Plan, usable: pd.DataFrame, model: str) -> CustomerHoldout:
    train = _slice_dates(usable, plan.holdout_training_dates)
    test = _slice_dates(usable, (plan.holdout_date,))
    predicted = _predict_value_model(model, train, test, build)
    actual = test["future_sales"].to_numpy(dtype=float)
    seen_mask = test["customer_id"].isin(set(train["customer_id"])).to_numpy()
    return CustomerHoldout(
        model=model,
        observation_date=_as_date(plan.holdout_date),
        sample_count=int(len(test)),
        customer_ids=tuple(test["customer_id"].astype(str)),
        actual=tuple(float(value) for value in actual),
        predicted=tuple(float(value) for value in predicted),
        probabilities=None,
        metrics=evaluate_regression(actual, predicted),
        confusion=None,
        false_positive_count=None,
        false_negative_count=None,
        seen_customers=_value_cohort("seen", actual, predicted, seen_mask),
        new_customers=_value_cohort("new", actual, predicted, ~seen_mask),
        note=(
            "The final holdout was scored once after model selection. "
            "The target is sales in the outcome window, including zeros and negative sales. "
            "It is not profit and it is not customer lifetime value."
        ),
    )


def _purchase_future(build: object, plan: _Plan, model: str, threshold: float, calibrate: bool) -> pd.DataFrame:
    if build.future.empty:
        return _empty_predictions(_PURCHASE_COLUMNS)
    tune = _slice_dates(build.snapshots, plan.holdout_training_dates)
    probabilities, labels, _ = _predict_purchase_model(
        model,
        build.snapshots,
        build.future,
        build,
        threshold=threshold,
        calibrate=calibrate,
        tune_frame=tune,
    )
    missing = _missing_counts(build.future, build.feature_columns)
    return pd.DataFrame(
        {
            "customer_id": build.future["customer_id"].astype(str),
            "observation_date": build.future["observation_date"],
            "predicted_purchase_probability": probabilities,
            "predicted_purchase_class": labels.astype(int),
            "selected_model": model,
            "horizon_days": build.configuration.horizon_days,
            "missing_feature_count": missing,
        }
    )


def _value_future(build: object, plan: _Plan, usable: pd.DataFrame, model: str) -> pd.DataFrame:
    if build.future.empty:
        return _empty_predictions(_VALUE_COLUMNS)
    tune = _slice_dates(usable, plan.holdout_training_dates)
    predicted = _predict_value_model(model, usable, build.future, build, tune_frame=tune)
    missing = _missing_counts(build.future, build.feature_columns)
    return pd.DataFrame(
        {
            "customer_id": build.future["customer_id"].astype(str),
            "observation_date": build.future["observation_date"],
            "predicted_future_sales": predicted,
            "selected_model": model,
            "horizon_days": build.configuration.horizon_days,
            "missing_feature_count": missing,
        }
    )


def _predict_purchase_model(
    model: str,
    train: pd.DataFrame,
    test: pd.DataFrame,
    build: object,
    *,
    threshold: float,
    calibrate: bool,
    tune_frame: pd.DataFrame | None = None,
    budget: PredictiveBudget | None = None,
) -> tuple[np.ndarray, np.ndarray, bool]:
    if model == "purchase_rate":
        rate = float(train["purchased"].mean()) if len(train) else 0.0
        probabilities = np.repeat(rate, len(test))
        return probabilities, (probabilities >= threshold).astype(int), False
    if calibrate:
        base, calibration = _calibration_split(train)
        if calibration is not None and _purchase_ready(model, base, build.feature_columns):
            raw_calibration = _raw_purchase_probabilities(model, base, calibration, build, budget=budget)
            raw_test = _raw_purchase_probabilities(model, base, test, build, budget=budget)
            scaled = platt_scale(calibration["purchased"], raw_calibration, raw_test)
            if scaled is not None:
                return scaled, (scaled >= threshold).astype(int), True
    probabilities = _raw_purchase_probabilities(
        model, train, test, build, tune_frame=tune_frame, budget=budget
    )
    return probabilities, (probabilities >= threshold).astype(int), False


def _raw_purchase_probabilities(
    model: str,
    train: pd.DataFrame,
    test: pd.DataFrame,
    build: object,
    tune_frame: pd.DataFrame | None = None,
    budget: PredictiveBudget | None = None,
) -> np.ndarray:
    rules = budget or PredictiveBudget()
    train_matrix, test_matrix = _fit_transform(train, test, build.feature_columns)
    labels = train["purchased"].to_numpy(dtype=int)
    if model in BOOSTED_CLASSIFIERS:
        parameters = _classifier_parameters(model, train, build.feature_columns, tune_frame, rules)
        fitted = fit_classifier(
            model,
            train_matrix,
            labels,
            groups=None if parameters is not None else _group_labels(train),
            parameters=parameters,
            max_configurations=rules.max_hyperparameter_configurations,
        )
        return predict_probabilities(fitted, test_matrix)
    if model == "logistic_regression":
        estimator = LogisticRegression(max_iter=1000, random_state=rules.random_seed, solver="lbfgs")
    else:
        estimator = RandomForestClassifier(
            n_estimators=100,
            max_depth=4,
            min_samples_leaf=2,
            random_state=rules.random_seed,
            n_jobs=rules.cpu_threads,
        )
    estimator.fit(train_matrix, labels)
    positive = list(estimator.classes_).index(1)
    return estimator.predict_proba(test_matrix)[:, positive]


def _calibration_split(train: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Keep the later training dates for calibration. They are not the holdout."""
    dates = _unique_dates(train["observation_date"])
    if len(dates) < 4:
        return train, None
    cut = max(1, int(len(dates) * 0.7))
    if cut >= len(dates):
        return train, None
    calibration = _slice_dates(train, tuple(dates[cut:]))
    if len(calibration) < 30 or calibration["purchased"].nunique() < 2:
        return train, None
    return _slice_dates(train, tuple(dates[:cut])), calibration


def _predict_value_model(
    model: str,
    train: pd.DataFrame,
    test: pd.DataFrame,
    build: object,
    tune_frame: pd.DataFrame | None = None,
    budget: PredictiveBudget | None = None,
) -> np.ndarray:
    rules = budget or PredictiveBudget()
    if model == "two_stage":
        return _predict_two_stage(train, test, build)
    if model in BOOSTED_REGRESSORS:
        train_matrix, test_matrix = _fit_transform(train, test, build.feature_columns)
        parameters = _regressor_parameters(model, train, build.feature_columns, tune_frame, rules)
        fitted = fit_regressor(
            model,
            train_matrix,
            train["future_sales"].to_numpy(dtype=float),
            groups=None if parameters is not None else _group_labels(train),
            parameters=parameters,
            max_configurations=rules.max_hyperparameter_configurations,
        )
        return predict_regressor(fitted, test_matrix)
    if model == "spend_rate":
        return _spend_rate(train, test, build.configuration)
    train_matrix, test_matrix = _fit_transform(train, test, build.feature_columns)
    target = train["future_sales"].to_numpy(dtype=float)
    if model == "ridge":
        estimator = Ridge(alpha=1.0)
    else:
        estimator = RandomForestRegressor(
            n_estimators=100,
            max_depth=4,
            min_samples_leaf=2,
            random_state=rules.random_seed,
            n_jobs=rules.cpu_threads,
        )
    estimator.fit(train_matrix, target)
    return estimator.predict(test_matrix).astype(float)


def _predict_two_stage(train: pd.DataFrame, test: pd.DataFrame, build: object) -> np.ndarray:
    """Expected sales = P(sales > 0) * E[sales | sales > 0] + P(sales <= 0) * E[sales | sales <= 0]."""
    sales = pd.to_numeric(train["future_sales"], errors="coerce")
    positive_label = (sales > 0).to_numpy(dtype=int)
    if len(set(positive_label.tolist())) >= 2 and len(train) >= _LOGISTIC_MIN_ROWS and _has_usable_feature(train, build.feature_columns):
        train_matrix, test_matrix = _fit_transform(train, test, build.feature_columns)
        estimator = LogisticRegression(max_iter=1000, random_state=0, solver="lbfgs")
        estimator.fit(train_matrix, positive_label)
        positive = list(estimator.classes_).index(1)
        probability = estimator.predict_proba(test_matrix)[:, positive]
    else:
        rate = float(positive_label.mean()) if len(positive_label) else 0.0
        probability = np.repeat(rate, len(test))
    positive_rows = train.loc[sales > 0]
    if len(positive_rows) >= _RIDGE_MIN_ROWS and _has_usable_feature(positive_rows, build.feature_columns):
        conditional = _predict_value_model("ridge", positive_rows, test, build)
    elif len(positive_rows):
        conditional = np.repeat(float(positive_rows["future_sales"].mean()), len(test))
    else:
        conditional = np.zeros(len(test))
    nonpositive = train.loc[sales <= 0, "future_sales"]
    residual = float(pd.to_numeric(nonpositive, errors="coerce").mean()) if len(nonpositive) else 0.0
    if not np.isfinite(residual):
        residual = 0.0
    return probability * conditional + (1.0 - probability) * residual


def _spend_rate(train: pd.DataFrame, test: pd.DataFrame, configuration: CustomerSnapshotConfiguration) -> np.ndarray:
    scale = configuration.horizon_days / configuration.observation_days
    train_sales = pd.to_numeric(train["window_sales"], errors="coerce")
    median = float(train_sales.median()) if bool(train_sales.notna().any()) else 0.0
    values = pd.to_numeric(test["window_sales"], errors="coerce").to_numpy(dtype=float)
    values = np.where(np.isfinite(values), values, median)
    return values * scale


def _group_labels(frame: pd.DataFrame) -> np.ndarray:
    """One snapshot-date label per row, in the row order already used for training."""
    return pd.to_datetime(frame["observation_date"]).dt.strftime("%Y-%m-%d").to_numpy()


def _classifier_parameters(
    model: str,
    train: pd.DataFrame,
    features: tuple[str, ...],
    tune_frame: pd.DataFrame | None,
    budget: PredictiveBudget | None = None,
) -> dict[str, float | int] | None:
    """Freeze parameters on the embargoed pre-holdout dates when a final refit includes the holdout."""
    if tune_frame is None:
        return None
    rules = budget or PredictiveBudget()
    matrix, _ = _fit_transform(tune_frame, tune_frame, features)
    labels = tune_frame["purchased"].to_numpy(dtype=int)
    return select_classifier_parameters(
        model,
        matrix,
        labels,
        groups=_group_labels(tune_frame),
        max_configurations=rules.max_hyperparameter_configurations,
    )


def _regressor_parameters(
    model: str,
    train: pd.DataFrame,
    features: tuple[str, ...],
    tune_frame: pd.DataFrame | None,
    budget: PredictiveBudget | None = None,
) -> dict[str, float | int] | None:
    """Freeze parameters on the embargoed pre-holdout dates when a final refit includes the holdout."""
    if tune_frame is None:
        return None
    rules = budget or PredictiveBudget()
    matrix, _ = _fit_transform(tune_frame, tune_frame, features)
    target = tune_frame["future_sales"].to_numpy(dtype=float)
    return select_regressor_parameters(
        model,
        matrix,
        target,
        groups=_group_labels(tune_frame),
        max_configurations=rules.max_hyperparameter_configurations,
    )


def _advanced_names(budget: PredictiveBudget) -> set[str]:
    if budget.advanced_models:
        return set()
    return set(BOOSTED_CLASSIFIERS)


def _candidate_skip(model: str, budget: PredictiveBudget, evaluated: int, started: float) -> str | None:
    if not budget.advanced_models and model in BOOSTED_CLASSIFIERS:
        return f"{model} was skipped because the training budget turns advanced models off."
    if budget.max_candidates is not None and evaluated >= budget.max_candidates:
        return f"{model} was skipped because the training budget allows {budget.max_candidates} candidates."
    if budget.max_fit_seconds is not None and time.perf_counter() - started >= budget.max_fit_seconds:
        return (
            f"{model} was skipped because the fitting time budget of {budget.max_fit_seconds:.0f} seconds was reached. "
            "The comparison is incomplete."
        )
    return None


def _budget_incomplete(comparison: tuple[CustomerModelComparison, ...] | list[CustomerModelComparison]) -> bool:
    return any(item.exclusion_reason is not None and "incomplete" in item.exclusion_reason for item in comparison)


def _skipped_purchase(model: str, reason: str) -> CustomerModelComparison:
    return CustomerModelComparison(
        model=model,
        eligible=False,
        window_count=0,
        metrics=None,
        primary_metric="Average precision",
        primary_score=None,
        confusion=None,
        exclusion_reason=reason,
    )


def _skipped_value(model: str, reason: str) -> CustomerModelComparison:
    return CustomerModelComparison(
        model=model,
        eligible=False,
        window_count=0,
        metrics=None,
        primary_metric="WAPE",
        primary_score=None,
        confusion=None,
        exclusion_reason=reason,
    )


def _fit_transform(
    train: pd.DataFrame,
    test: pd.DataFrame,
    features: tuple[str, ...],
) -> tuple[np.ndarray, np.ndarray]:
    """Impute and scale on the training rows, then apply that fit to both sets."""
    keep = [feature for feature in features if pd.to_numeric(train[feature], errors="coerce").notna().any()]
    train_values = train.loc[:, keep].apply(pd.to_numeric, errors="coerce")
    test_values = test.loc[:, keep].apply(pd.to_numeric, errors="coerce")
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    trained = scaler.fit_transform(imputer.fit_transform(train_values))
    transformed = scaler.transform(imputer.transform(test_values))
    return trained, transformed


def _purchase_ready(model: str, train: pd.DataFrame, features: tuple[str, ...]) -> bool:
    if train.empty:
        return False
    if model == "purchase_rate":
        return True
    labels = train["purchased"].to_numpy(dtype=int)
    if len(set(labels.tolist())) < 2 or not _has_usable_feature(train, features):
        return False
    if model in BOOSTED_CLASSIFIERS and package_availability()[model] is not None:
        return False
    if model == "logistic_regression":
        minimum = _LOGISTIC_MIN_ROWS
    else:
        minimum = _FOREST_MIN_ROWS
    return len(train) >= minimum


def _value_ready(model: str, train: pd.DataFrame, features: tuple[str, ...]) -> bool:
    if train.empty:
        return False
    if model == "spend_rate":
        return True
    if model == "two_stage":
        return _two_stage_ready(train, features)
    if model in BOOSTED_REGRESSORS and package_availability()[model] is not None:
        return False
    if not _has_usable_feature(train, features):
        return False
    if model == "ridge":
        minimum = _RIDGE_MIN_ROWS
    else:
        minimum = _FOREST_MIN_ROWS
    return len(train) >= minimum


def _two_stage_ready(train: pd.DataFrame, features: tuple[str, ...]) -> bool:
    sales = pd.to_numeric(train["future_sales"], errors="coerce")
    return len(train) >= _RIDGE_MIN_ROWS and int((sales > 0).sum()) >= _RIDGE_MIN_ROWS and _has_usable_feature(train, features)


def _has_usable_feature(frame: pd.DataFrame, features: tuple[str, ...]) -> bool:
    return any(pd.to_numeric(frame[feature], errors="coerce").notna().any() for feature in features)


def _classification_metrics(
    actual: np.ndarray,
    predicted: np.ndarray,
    probabilities: np.ndarray,
) -> ClassificationEvaluation:
    scored = evaluate_classification(actual, predicted, positive_scores=probabilities)
    if len(set(actual.tolist())) >= 2:
        return scored
    count = int(actual.size)
    reason = "This metric is unavailable because the snapshot date has one purchase class."
    return ClassificationEvaluation(
        sample_count=count,
        accuracy=scored.accuracy,
        precision=_unavailable("Precision", count, reason),
        recall=_unavailable("Recall", count, reason),
        f1=_unavailable("F1", count, reason),
        roc_auc=_unavailable("ROC-AUC", count, reason),
        average_precision=_unavailable("Average precision", count, reason),
    )


def _purchase_cohort(
    cohort: str,
    actual: np.ndarray,
    predicted: np.ndarray,
    probabilities: np.ndarray,
    mask: np.ndarray,
) -> CustomerCohortScore | None:
    if not bool(mask.any()):
        return None
    return CustomerCohortScore(
        cohort=cohort,
        sample_count=int(mask.sum()),
        metrics=_classification_metrics(actual[mask], predicted[mask], probabilities[mask]),
        note="Seen customers appear in the holdout training snapshots. New customers do not.",
    )


def _value_cohort(
    cohort: str,
    actual: np.ndarray,
    predicted: np.ndarray,
    mask: np.ndarray,
) -> CustomerCohortScore | None:
    if not bool(mask.any()):
        return None
    return CustomerCohortScore(
        cohort=cohort,
        sample_count=int(mask.sum()),
        metrics=evaluate_regression(actual[mask], predicted[mask]),
        note="Seen customers appear in the holdout training snapshots. New customers do not.",
    )


def _class_balance(snapshots: pd.DataFrame, plan: _Plan | None) -> PurchaseClassBalance | None:
    if snapshots.empty:
        return None
    labels = snapshots["purchased"].to_numpy(dtype=int)
    development = snapshots
    holdout_labels: np.ndarray | None = None
    if plan is not None:
        development = snapshots.loc[snapshots["observation_date"] < plan.holdout_date]
        holdout = snapshots.loc[snapshots["observation_date"] == plan.holdout_date, "purchased"].to_numpy(dtype=int)
        holdout_labels = holdout
    development_labels = development["purchased"].to_numpy(dtype=int) if not development.empty else np.array([], dtype=int)
    return PurchaseClassBalance(
        labelled_positive=int((labels == 1).sum()),
        labelled_negative=int((labels == 0).sum()),
        development_positive=int((development_labels == 1).sum()),
        development_negative=int((development_labels == 0).sum()),
        holdout_positive=None if holdout_labels is None else int((holdout_labels == 1).sum()),
        holdout_negative=None if holdout_labels is None else int((holdout_labels == 0).sum()),
        note=(
            "Class totals describe labelled snapshots. Development totals exclude the final holdout date. "
            "They are not used as a tuning input."
        ),
    )


def _value_summary(snapshots: pd.DataFrame, usable: pd.DataFrame) -> ValueTargetSummary | None:
    if snapshots.empty:
        return None
    values = pd.to_numeric(snapshots["future_sales"], errors="coerce")
    finite = values[np.isfinite(values.to_numpy(dtype=float))]
    array = finite.to_numpy(dtype=float)
    return ValueTargetSummary(
        sample_count=int(array.size),
        zero_count=int(np.isclose(array, 0.0).sum()) if array.size else 0,
        negative_count=int((array < 0).sum()) if array.size else 0,
        mean=None if array.size == 0 else float(np.mean(array)),
        median=None if array.size == 0 else float(np.median(array)),
        minimum=None if array.size == 0 else float(np.min(array)),
        maximum=None if array.size == 0 else float(np.max(array)),
        missing_target_count=int(len(snapshots) - len(usable)),
        note=(
            "The target is sales inside the outcome window. A complete window with no order is zero. "
            "Negative sales stay in the target. Profit is a separate measure and is not the target. "
            "This is not customer lifetime value."
        ),
    )


def _finite_targets(snapshots: pd.DataFrame) -> pd.DataFrame:
    if snapshots.empty:
        return snapshots
    values = pd.to_numeric(snapshots["future_sales"], errors="coerce")
    return snapshots.loc[np.isfinite(values.to_numpy(dtype=float))].reset_index(drop=True)


def _excluded_purchase(model: str, train: pd.DataFrame, features: tuple[str, ...]) -> CustomerModelComparison:
    return CustomerModelComparison(
        model=model,
        eligible=False,
        window_count=0,
        metrics=None,
        primary_metric="Average precision",
        primary_score=None,
        confusion=None,
        exclusion_reason=_purchase_exclusion(model, train, features),
    )


def _excluded_value(model: str, train: pd.DataFrame, features: tuple[str, ...]) -> CustomerModelComparison:
    return CustomerModelComparison(
        model=model,
        eligible=False,
        window_count=0,
        metrics=None,
        primary_metric="WAPE",
        primary_score=None,
        confusion=None,
        exclusion_reason=_value_exclusion(model, train, features),
    )


def _purchase_exclusion(model: str, train: pd.DataFrame, features: tuple[str, ...]) -> str:
    if model == "purchase_rate":
        return "The purchase-rate baseline needs at least one training snapshot."
    if model in BOOSTED_CLASSIFIERS and package_availability()[model] is not None:
        return availability_note(model)
    if train.empty or "purchased" not in train.columns or len(set(train["purchased"].tolist())) < 2:
        return "Logistic regression, the random forest, and the boosting classifiers need both purchase classes in the longest training window."
    if not _has_usable_feature(train, features):
        return "The model needs at least one feature with a training value."
    minimum = _LOGISTIC_MIN_ROWS if model == "logistic_regression" else _FOREST_MIN_ROWS
    return f"{model} needs at least {minimum} training rows before it is compared."


def _value_exclusion(model: str, train: pd.DataFrame, features: tuple[str, ...]) -> str:
    if model == "spend_rate":
        return "The spend-rate baseline needs at least one training snapshot."
    if model == "two_stage":
        return "The two-stage model needs at least 20 training rows and 20 rows with future sales above zero."
    if model in BOOSTED_REGRESSORS and package_availability()[model] is not None:
        return availability_note(model)
    if not _has_usable_feature(train, features):
        return "The model needs at least one feature with a training value."
    minimum = _RIDGE_MIN_ROWS if model == "ridge" else _FOREST_MIN_ROWS
    return f"{model} needs at least {minimum} training rows before it is compared."


def _choose(scores: dict[str, float], order: tuple[str, ...], *, higher: bool) -> str | None:
    """Return the best model. Equal rounded scores keep the earlier, simpler model."""
    if not scores:
        return None

    def sort_key(model: str) -> tuple[float, int]:
        direction = -scores[model] if higher else scores[model]
        return (round(direction, _TIE_DECIMALS), order.index(model))

    return sorted(scores, key=sort_key)[0]


def _slice_dates(frame: pd.DataFrame, dates: tuple[pd.Timestamp, ...]) -> pd.DataFrame:
    if frame.empty or not dates:
        return frame.iloc[0:0].copy()
    selected = frame.loc[frame["observation_date"].isin(dates)]
    return selected.sort_values(["observation_date", "customer_id"], kind="mergesort").reset_index(drop=True)


def _unique_dates(values: pd.Series) -> list[pd.Timestamp]:
    stamps = [pd.Timestamp(value) for value in pd.to_datetime(values).drop_duplicates().tolist()]
    return sorted(stamps)


def _confusion(actual: np.ndarray, predicted: np.ndarray) -> tuple[int, int, int, int] | None:
    if actual.size == 0:
        return None
    matrix = confusion_matrix(actual, predicted, labels=[0, 1])
    true_negative, false_positive, false_negative, true_positive = matrix.ravel()
    return int(true_negative), int(false_positive), int(false_negative), int(true_positive)


def _missing_counts(frame: pd.DataFrame, features: tuple[str, ...]) -> list[int]:
    values = frame.loc[:, list(features)].apply(pd.to_numeric, errors="coerce")
    return [int(count) for count in values.isna().sum(axis=1).tolist()]


def _empty_predictions(columns: tuple[str, ...]) -> pd.DataFrame:
    return pd.DataFrame(columns=list(columns))


def _prediction_date(build: object) -> date | None:
    if build.prediction_date is None:
        return None
    return _as_date(build.prediction_date)


def _as_date(stamp: pd.Timestamp) -> date:
    return pd.Timestamp(stamp).date()


def _date_tuple(stamps: tuple[pd.Timestamp, ...]) -> tuple[date, ...]:
    return tuple(_as_date(stamp) for stamp in stamps)


def _unavailable(name: str, sample_count: int, note: str) -> MetricValue:
    return MetricValue(name=name, value=None, sample_count=sample_count, note=note)


def _purchase_warnings() -> tuple[str, ...]:
    return (
        "A predicted purchase is not a guarantee. The probability is separate from the class. The class uses a threshold chosen on earlier validation dates by balanced accuracy. That threshold is a reporting choice, not a universal business optimum.",
        "The model is selected by mean average precision on earlier snapshot dates that contain both classes. F1 is reported at the chosen threshold and is not the selection metric.",
        "Calibration, when used, is fit on the later dates inside each training window. It is not fit on the final holdout. It is used only when that earlier comparison has a lower Brier score.",
        "Missing feature values are median-imputed inside each training set. They are not filled with zero. The customer id is not a feature.",
        "Ranking lift compares a top slice with the purchase rate in that same population. It is not a causal marketing effect.",
        "This is not a customer lifetime value.",
    )


def _value_warnings() -> tuple[str, ...]:
    return (
        "Predicted sales are the total inside one future window. They are not customer lifetime value, profit, or an inventory requirement.",
        "A complete window with no order has a target of zero. MAPE is withheld when an actual value is zero, and WAPE is withheld when the actual values sum to zero.",
        "The spend-rate baseline is retained unless another model has a lower mean score and is lower on at least half of the earlier snapshot dates.",
        "The two-stage estimate is the probability of positive future sales times expected sales given positive sales, plus the mean of zero and negative training sales for the other customers. Negative sales stay in the original target.",
        "Missing feature values are median-imputed inside each training set. They are not filled with zero. The customer id is not a feature.",
        "Negative predictions are kept. High-value customers and negative sales are not removed.",
    )
