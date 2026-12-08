"""Customer purchase and future-sales figures for one canonical table.

Both results come from the public predictive engines. This module does not
fit a second model and it does not import Streamlit or Plotly.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from dashboard.predictive_data import format_metric
from src.predictive.config import PredictiveBudget
from src.predictive.customer_models import predict_customer_purchase, predict_future_customer_value
from src.predictive.customer_snapshots import build_customer_snapshots
from src.predictive.exceptions import PredictiveDataError
from src.predictive.types import CustomerPurchasePrediction, CustomerValuePrediction

DEFAULT_OBSERVATION_DAYS = 180
DEFAULT_HORIZON_DAYS = 90
DEFAULT_SNAPSHOT_FREQUENCY = "month"
DEFAULT_MIN_HISTORY_DAYS = 0
DEFAULT_MIN_PRIOR_ORDERS = 1
DEFAULT_MIN_TRAIN_SNAPSHOTS = 3
ALL_CUSTOMERS = "All"
PREDICTED_PURCHASE = "Predicted purchase"
PREDICTED_NO_PURCHASE = "Predicted no purchase"
SALES_ABOVE_ZERO = "Predicted sales above zero"
SALES_ZERO = "Predicted zero sales"

_MODEL_LABELS = {
    "purchase_rate": "Purchase rate",
    "logistic_regression": "Logistic regression",
    "random_forest": "Random forest",
    "spend_rate": "Spend rate",
    "ridge": "Ridge regression",
    "two_stage": "Two-stage expected sales",
    "xgboost": "XGBoost",
    "lightgbm": "LightGBM",
    "catboost": "CatBoost",
}
@dataclass(frozen=True)
class CustomerPredictionRun:
    """Both customer engines for one dataset and one shared configuration."""

    status: str
    error_code: str | None
    error_message: str | None
    observation_days: int
    horizon_days: int
    snapshot_frequency: str
    min_history_days: int
    min_prior_orders: int
    min_train_snapshots: int
    purchase: CustomerPurchasePrediction | None
    value: CustomerValuePrediction | None


@dataclass(frozen=True)
class PurchasePresentation:
    """Purchase table, charts, and exports for the current display filter."""

    matched: int
    purchasers: int
    non_purchasers: int
    average_probability: float | None
    positive_proportion: float | None
    selected_label: str | None
    validation_f1: float | None
    holdout_accuracy: float | None
    holdout_precision: float | None
    holdout_recall: float | None
    holdout_f1: float | None
    holdout_roc_auc: float | None
    holdout_average_precision: float | None
    table: pd.DataFrame
    confusion: pd.DataFrame
    probability_bins: tuple[str, ...]
    probability_counts: tuple[float, ...]
    class_labels: tuple[str, ...]
    class_counts: tuple[float, ...]
    holdout_labels: tuple[str, ...]
    holdout_counts: tuple[float, ...]
    csv: str
    notes: tuple[str, ...]
    decision_threshold: float | None = None
    validation_brier: float | None = None
    holdout_brier: float | None = None
    holdout_log_loss: float | None = None
    holdout_calibration_error: float | None = None
    calibration_note: str = ""
    threshold_table: pd.DataFrame = field(default_factory=pd.DataFrame)
    ranking_table: pd.DataFrame = field(default_factory=pd.DataFrame)


@dataclass(frozen=True)
class ValuePresentation:
    """Future-sales table, charts, and exports for the current display filter."""

    matched: int
    total_predicted_sales: float | None
    average_predicted_sales: float | None
    median_predicted_sales: float | None
    zero_predictions: int
    selected_label: str | None
    validation_wape: float | None
    holdout_mae: float | None
    holdout_rmse: float | None
    holdout_wape: float | None
    holdout_mape: float | None
    holdout_r2: float | None
    table: pd.DataFrame
    sales_bins: tuple[str, ...]
    sales_counts: tuple[float, ...]
    top_labels: tuple[str, ...]
    top_sales: tuple[float, ...]
    segment_labels: tuple[str, ...]
    segment_sales: tuple[float, ...]
    segment_note: str | None
    csv: str
    notes: tuple[str, ...]
    baseline_label: str | None = None
    baseline_wape: float | None = None
    beats_baseline: bool = False
    two_stage_note: str = ""
    holdout_actual_total: float | None = None
    holdout_predicted_total: float | None = None
    group_table: pd.DataFrame = field(default_factory=pd.DataFrame)


def customer_cache_key(
    dataset_id: str,
    observation_days: int,
    horizon_days: int,
    snapshot_frequency: str,
    min_history_days: int,
    min_prior_orders: int,
    min_train_snapshots: int,
    customer_ids: tuple[str, ...] | None = None,
    budget_mode: str = "standard",
) -> str:
    """Return the cache key for one shared customer-model configuration."""
    key = "|".join(
        (
            "customer",
            dataset_id,
            str(observation_days),
            str(horizon_days),
            snapshot_frequency,
            str(min_history_days),
            str(min_prior_orders),
            str(min_train_snapshots),
            _subset_token(customer_ids),
        )
    )
    if budget_mode != "standard":
        return key + "|" + budget_mode
    return key


def load_customer_predictions(
    cache: dict[str, object],
    dataset_id: str,
    frame: pd.DataFrame,
    observation_days: int = DEFAULT_OBSERVATION_DAYS,
    horizon_days: int = DEFAULT_HORIZON_DAYS,
    snapshot_frequency: str = DEFAULT_SNAPSHOT_FREQUENCY,
    min_history_days: int = DEFAULT_MIN_HISTORY_DAYS,
    min_prior_orders: int = DEFAULT_MIN_PRIOR_ORDERS,
    min_train_snapshots: int = DEFAULT_MIN_TRAIN_SNAPSHOTS,
    customer_ids: tuple[str, ...] | None = None,
    budget: PredictiveBudget | None = None,
    progress: Callable[[str], None] | None = None,
) -> CustomerPredictionRun:
    """Return a cached run, fitting both engines when the key is new."""
    key = customer_cache_key(
        dataset_id,
        observation_days,
        horizon_days,
        snapshot_frequency,
        min_history_days,
        min_prior_orders,
        min_train_snapshots,
        customer_ids,
        "standard" if budget is None else budget.mode,
    )
    found = cache.get(key)
    if isinstance(found, CustomerPredictionRun):
        return found
    run = build_customer_predictions(
        frame,
        observation_days=observation_days,
        horizon_days=horizon_days,
        snapshot_frequency=snapshot_frequency,
        min_history_days=min_history_days,
        min_prior_orders=min_prior_orders,
        min_train_snapshots=min_train_snapshots,
        customer_ids=customer_ids,
        budget=budget,
        progress=progress,
    )
    cache[key] = run
    return run


def build_customer_predictions(
    frame: pd.DataFrame,
    *,
    observation_days: int = DEFAULT_OBSERVATION_DAYS,
    horizon_days: int = DEFAULT_HORIZON_DAYS,
    snapshot_frequency: str = DEFAULT_SNAPSHOT_FREQUENCY,
    min_history_days: int = DEFAULT_MIN_HISTORY_DAYS,
    min_prior_orders: int = DEFAULT_MIN_PRIOR_ORDERS,
    min_train_snapshots: int = DEFAULT_MIN_TRAIN_SNAPSHOTS,
    customer_ids: tuple[str, ...] | None = None,
    budget: PredictiveBudget | None = None,
    progress: Callable[[str], None] | None = None,
) -> CustomerPredictionRun:
    """Call both public engines with the same windows. ``frame`` is not modified."""
    settings = dict(
        observation_days=observation_days,
        horizon_days=horizon_days,
        snapshot_frequency=snapshot_frequency,
        min_history_days=min_history_days,
        min_prior_orders=min_prior_orders,
        min_train_snapshots=min_train_snapshots,
        customer_ids=_engine_ids(customer_ids),
    )
    try:
        snapshot_build = build_customer_snapshots(frame, **settings)
        purchase = predict_customer_purchase(
            frame, snapshot_build=snapshot_build, budget=budget, progress=progress, **settings
        )
        value = predict_future_customer_value(
            frame, snapshot_build=snapshot_build, budget=budget, progress=progress, **settings
        )
    except PredictiveDataError as exc:
        return CustomerPredictionRun(
            status="error",
            error_code=exc.code,
            error_message=str(exc),
            observation_days=observation_days,
            horizon_days=horizon_days,
            snapshot_frequency=snapshot_frequency,
            min_history_days=min_history_days,
            min_prior_orders=min_prior_orders,
            min_train_snapshots=min_train_snapshots,
            purchase=None,
            value=None,
        )
    return CustomerPredictionRun(
        status="ready",
        error_code=None,
        error_message=None,
        observation_days=observation_days,
        horizon_days=horizon_days,
        snapshot_frequency=snapshot_frequency,
        min_history_days=min_history_days,
        min_prior_orders=min_prior_orders,
        min_train_snapshots=min_train_snapshots,
        purchase=purchase,
        value=value,
    )


def present_purchase(
    run: CustomerPredictionRun,
    *,
    customer_id: str = "",
    predicted_class: str = ALL_CUSTOMERS,
) -> PurchasePresentation:
    """Filter the purchase display. Summary inputs stay on the full run."""
    purchase = run.purchase
    if purchase is None:
        return _empty_purchase(())
    full = _purchase_frame(purchase)
    filtered = _filter_id(full, customer_id)
    if predicted_class == PREDICTED_PURCHASE:
        filtered = filtered.loc[filtered["Predicted purchase class"].eq(PREDICTED_PURCHASE)]
    elif predicted_class == PREDICTED_NO_PURCHASE:
        filtered = filtered.loc[filtered["Predicted purchase class"].eq(PREDICTED_NO_PURCHASE)]
    filtered = filtered.reset_index(drop=True)
    probabilities = pd.to_numeric(filtered["Purchase probability"], errors="coerce") if not filtered.empty else pd.Series(dtype=float)
    bins, counts = _probability_bins(probabilities)
    class_labels, class_counts = _class_counts(filtered)
    holdout_labels, holdout_counts, confusion = _holdout_purchase(purchase)
    metrics = None if purchase.final_holdout is None else purchase.final_holdout.metrics
    return PurchasePresentation(
        matched=len(filtered),
        purchasers=int(full["Predicted purchase class"].eq(PREDICTED_PURCHASE).sum()) if not full.empty else 0,
        non_purchasers=int(full["Predicted purchase class"].eq(PREDICTED_NO_PURCHASE).sum()) if not full.empty else 0,
        average_probability=_mean(full["Purchase probability"]) if not full.empty else None,
        positive_proportion=_positive_proportion(purchase),
        selected_label=_label(purchase.selected_model),
        validation_f1=purchase.reporting_f1,
        holdout_accuracy=None if metrics is None else metrics.accuracy.value,
        holdout_precision=None if metrics is None else metrics.precision.value,
        holdout_recall=None if metrics is None else metrics.recall.value,
        holdout_f1=None if metrics is None else metrics.f1.value,
        holdout_roc_auc=None if metrics is None else metrics.roc_auc.value,
        holdout_average_precision=None if metrics is None else metrics.average_precision.value,
        table=_display_purchase(filtered),
        confusion=confusion,
        probability_bins=bins,
        probability_counts=counts,
        class_labels=class_labels,
        class_counts=class_counts,
        holdout_labels=holdout_labels,
        holdout_counts=holdout_counts,
        csv=filtered.to_csv(index=False),
        notes=_purchase_notes(purchase, probabilities),
        decision_threshold=purchase.decision_threshold,
        validation_brier=None if purchase.validation_reliability is None else purchase.validation_reliability.brier,
        holdout_brier=None if purchase.holdout_reliability is None else purchase.holdout_reliability.brier,
        holdout_log_loss=None if purchase.holdout_reliability is None else purchase.holdout_reliability.log_loss,
        holdout_calibration_error=None if purchase.holdout_reliability is None else purchase.holdout_reliability.calibration_error,
        calibration_note="" if purchase.holdout_reliability is None else purchase.holdout_reliability.note,
        threshold_table=_threshold_table(purchase.threshold_comparison),
        ranking_table=_ranking_table(purchase.holdout_ranking),
    )


def present_future_sales(
    run: CustomerPredictionRun,
    frame: pd.DataFrame | None = None,
    *,
    customer_id: str = "",
    sales_group: str = ALL_CUSTOMERS,
) -> ValuePresentation:
    """Filter the future-sales display. Summary inputs stay on the full run."""
    value = run.value
    if value is None:
        return _empty_value(())
    full = _value_frame(value)
    filtered = _filter_id(full, customer_id)
    amounts = pd.to_numeric(filtered["Predicted future sales"], errors="coerce") if not filtered.empty else pd.Series(dtype=float)
    if sales_group == SALES_ABOVE_ZERO and not filtered.empty:
        filtered = filtered.loc[amounts > 0]
        amounts = pd.to_numeric(filtered["Predicted future sales"], errors="coerce")
    elif sales_group == SALES_ZERO and not filtered.empty:
        filtered = filtered.loc[np.isclose(amounts.to_numpy(dtype=float), 0.0)]
        amounts = pd.to_numeric(filtered["Predicted future sales"], errors="coerce")
    filtered = filtered.reset_index(drop=True)
    full_amounts = pd.to_numeric(full["Predicted future sales"], errors="coerce") if not full.empty else pd.Series(dtype=float)
    bins, counts = _sales_bins(amounts)
    top_labels, top_sales = _top_customers(filtered)
    segment_labels, segment_sales, segment_note = _segments(frame, filtered)
    selected = _selected_comparison(value.comparison, value.selected_model)
    metrics = None if value.final_holdout is None else value.final_holdout.metrics
    return ValuePresentation(
        matched=len(filtered),
        total_predicted_sales=None if full_amounts.empty else float(full_amounts.sum()),
        average_predicted_sales=_mean(full_amounts),
        median_predicted_sales=None if full_amounts.empty else float(np.median(full_amounts.to_numpy(dtype=float))),
        zero_predictions=int(np.isclose(full_amounts.to_numpy(dtype=float), 0.0).sum()) if not full_amounts.empty else 0,
        selected_label=_label(value.selected_model),
        validation_wape=None if selected is None or selected.primary_metric != "WAPE" else selected.primary_score,
        holdout_mae=None if metrics is None else metrics.mae.value,
        holdout_rmse=None if metrics is None else metrics.rmse.value,
        holdout_wape=None if metrics is None else metrics.wape.value,
        holdout_mape=None if metrics is None else metrics.mape.value,
        holdout_r2=None if metrics is None else metrics.r2.value,
        table=_display_value(filtered),
        sales_bins=bins,
        sales_counts=counts,
        top_labels=top_labels,
        top_sales=top_sales,
        segment_labels=segment_labels,
        segment_sales=segment_sales,
        segment_note=segment_note,
        csv=filtered.to_csv(index=False),
        notes=_value_notes(value, full_amounts),
        baseline_label=_label(value.baseline_model),
        baseline_wape=value.baseline_score,
        beats_baseline=value.beats_baseline,
        two_stage_note=value.two_stage_note,
        holdout_actual_total=None if value.final_holdout is None else float(sum(value.final_holdout.actual)),
        holdout_predicted_total=None if value.final_holdout is None else float(sum(value.final_holdout.predicted)),
        group_table=_group_table(value.group_scores),
    )


def _threshold_table(rows: tuple[object, ...]) -> pd.DataFrame:
    records = []
    for row in rows:
        records.append(
            {
                "Threshold": f"{row.threshold:.1f}",
                "Precision": format_metric(row.precision, "score"),
                "Recall": format_metric(row.recall, "score"),
                "F1": format_metric(row.f1, "score"),
                "Specificity": format_metric(row.specificity, "score"),
                "Balanced accuracy": format_metric(row.balanced_accuracy, "score"),
                "Predicted positive rate": format_metric(row.predicted_positive_rate, "rate"),
                "Reporting choice": "Yes" if row.reporting_choice else "",
            }
        )
    return pd.DataFrame(records)


def _ranking_table(rows: tuple[object, ...]) -> pd.DataFrame:
    records = []
    for row in rows:
        records.append(
            {
                "Top slice": f"{row.fraction:.0%}",
                "Population": row.population_count,
                "Selected customers": row.selected_count,
                "Precision": format_metric(row.precision, "score"),
                "Recall": format_metric(row.recall, "score"),
                "Lift": format_metric(row.lift, "score"),
                "Note": row.note or "",
            }
        )
    return pd.DataFrame(records)


def _group_table(rows: tuple[object, ...]) -> pd.DataFrame:
    labels = {"zero": "Zero future sales", "positive": "Positive future sales", "negative": "Negative future sales"}
    records = []
    for row in rows:
        records.append(
            {
                "Group": labels.get(row.group, row.group),
                "Customers": row.sample_count,
                "MAE": format_metric(row.mae, "amount"),
                "Actual sales": format_metric(row.total_actual, "amount"),
                "Predicted sales": format_metric(row.total_predicted, "amount"),
            }
        )
    return pd.DataFrame(records)


def comparison_table(rows: tuple[object, ...], selected: str | None) -> pd.DataFrame:
    """Candidate scores. Missing values are N/A."""
    records = []
    for row in rows:
        records.append(
            {
                "Model": _label(getattr(row, "model", None)),
                "Selected": "Yes" if getattr(row, "model", None) == selected else "No",
                "Validation windows": str(getattr(row, "window_count", 0)) if getattr(row, "eligible", False) else "N/A",
                "Primary metric": getattr(row, "primary_metric", ""),
                "Validation score": format_metric(getattr(row, "primary_score", None), "score"),
                "Training seconds": "" if getattr(row, "fit_seconds", None) is None else f"{row.fit_seconds:.2f}",
                "Note": getattr(row, "exclusion_reason", None) or "",
            }
        )
    return pd.DataFrame.from_records(records)


def _purchase_frame(result: CustomerPurchasePrediction) -> pd.DataFrame:
    columns = [
        "Customer ID",
        "Observation date",
        "Purchase probability",
        "Predicted purchase class",
        "Prediction horizon (days)",
    ]
    if result.predictions.empty:
        return pd.DataFrame(columns=columns)
    frame = pd.DataFrame(
        {
            "Customer ID": result.predictions["customer_id"].astype(str),
            "Observation date": pd.to_datetime(result.predictions["observation_date"]).dt.strftime("%Y-%m-%d"),
            "Purchase probability": pd.to_numeric(result.predictions["predicted_purchase_probability"], errors="coerce"),
            "Predicted purchase class": [
                PREDICTED_PURCHASE if int(value) == 1 else PREDICTED_NO_PURCHASE
                for value in result.predictions["predicted_purchase_class"].tolist()
            ],
            "Prediction horizon (days)": result.predictions["horizon_days"].astype(int),
        }
    )
    return frame.sort_values(["Purchase probability", "Customer ID"], ascending=[False, True], kind="mergesort").reset_index(drop=True)


def _value_frame(result: CustomerValuePrediction) -> pd.DataFrame:
    columns = ["Customer ID", "Observation date", "Predicted future sales", "Prediction horizon (days)"]
    if result.predictions.empty:
        return pd.DataFrame(columns=columns)
    frame = pd.DataFrame(
        {
            "Customer ID": result.predictions["customer_id"].astype(str),
            "Observation date": pd.to_datetime(result.predictions["observation_date"]).dt.strftime("%Y-%m-%d"),
            "Predicted future sales": pd.to_numeric(result.predictions["predicted_future_sales"], errors="coerce"),
            "Prediction horizon (days)": result.predictions["horizon_days"].astype(int),
        }
    )
    return frame.sort_values(
        ["Predicted future sales", "Customer ID"],
        ascending=[False, True],
        kind="mergesort",
    ).reset_index(drop=True)


def _display_purchase(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return frame.copy()
    shown = frame.copy()
    shown["Purchase probability"] = shown["Purchase probability"].map(lambda value: format_metric(float(value), "rate"))
    return shown


def _display_value(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return frame.copy()
    shown = frame.copy()
    shown["Predicted future sales"] = shown["Predicted future sales"].map(lambda value: format_metric(float(value), "amount"))
    return shown


def _filter_id(frame: pd.DataFrame, customer_id: str) -> pd.DataFrame:
    text = customer_id.strip()
    if not text or frame.empty:
        return frame.copy()
    return frame.loc[frame["Customer ID"].eq(text)].copy()


def _purchase_notes(result: CustomerPurchasePrediction, probabilities: pd.Series) -> tuple[str, ...]:
    notes = list(result.warnings)
    if result.quality.customers_with_insufficient_history:
        notes.append(
            f"{result.quality.customers_with_insufficient_history} modelled customers did not qualify for a snapshot."
        )
    if result.quality.incomplete_snapshot_count:
        notes.append(
            f"{result.quality.incomplete_snapshot_count} customer snapshots had an incomplete outcome window and were not labelled as non-purchases."
        )
    holdout = result.final_holdout
    if holdout is not None and holdout.metrics.roc_auc.value is not None and holdout.metrics.roc_auc.value < 0.6:
        notes.append(
            f"Holdout ROC-AUC for this dataset is {holdout.metrics.roc_auc.value:.3f}. Ranking ability is weak."
        )
    if not probabilities.empty:
        share = float(probabilities.value_counts(normalize=True).max()) if probabilities.nunique(dropna=True) else 1.0
        if share >= 0.9:
            notes.append("Purchase probabilities are highly concentrated. Most customers received a similar score.")
    if result.selected_model is not None:
        notes.append("A predicted class is a model output. It is not a confirmed future purchase.")
    return tuple(dict.fromkeys(notes))


def _value_notes(result: CustomerValuePrediction, amounts: pd.Series) -> tuple[str, ...]:
    notes = list(result.warnings)
    if result.quality.incomplete_snapshot_count:
        notes.append(
            f"{result.quality.incomplete_snapshot_count} customer snapshots had an incomplete outcome window and were not treated as zero sales."
        )
    holdout = result.final_holdout
    if holdout is not None and holdout.metrics.wape.value is not None and holdout.metrics.wape.value >= 1:
        notes.append(
            f"Holdout WAPE for this dataset is {holdout.metrics.wape.value:.3f}. Errors are at least as large as the actual sales total."
        )
    if holdout is not None and holdout.metrics.r2.value is not None and holdout.metrics.r2.value < 0:
        notes.append(
            f"Holdout R² for this dataset is {holdout.metrics.r2.value:.3f}. The predictions are weaker than the average of the holdout actuals."
        )
    if not amounts.empty and float(np.isclose(amounts.to_numpy(dtype=float), 0.0).mean()) >= 0.8:
        notes.append("Most predicted future sales are zero. The distribution is highly concentrated.")
    notes.append("Predicted future customer sales cover one horizon. They are not lifetime value.")
    return tuple(dict.fromkeys(notes))


def _positive_proportion(result: CustomerPurchasePrediction) -> float | None:
    balance = result.class_balance
    if balance is None:
        return None
    total = balance.labelled_positive + balance.labelled_negative
    if total == 0:
        return None
    return balance.labelled_positive / total


def _holdout_purchase(
    result: CustomerPurchasePrediction,
) -> tuple[tuple[str, ...], tuple[float, ...], pd.DataFrame]:
    empty = pd.DataFrame(columns=["Actual class", "Predicted no purchase", "Predicted purchase"])
    holdout = result.final_holdout
    if holdout is None or holdout.confusion is None:
        return (), (), empty
    true_negative, false_positive, false_negative, true_positive = holdout.confusion
    labels = (
        "Holdout actual no purchase",
        "Holdout actual purchase",
        "Holdout predicted no purchase",
        "Holdout predicted purchase",
    )
    counts = (
        float(true_negative + false_positive),
        float(false_negative + true_positive),
        float(true_negative + false_negative),
        float(false_positive + true_positive),
    )
    confusion = pd.DataFrame(
        {
            "Actual class": ["No purchase", "Purchase"],
            "Predicted no purchase": [true_negative, false_negative],
            "Predicted purchase": [false_positive, true_positive],
        }
    )
    return labels, counts, confusion


def _probability_bins(probabilities: pd.Series) -> tuple[tuple[str, ...], tuple[float, ...]]:
    if probabilities.empty:
        return (), ()
    edges = [index / 10 for index in range(11)]
    labels = [f"{edges[index]:.1f} to {edges[index + 1]:.1f}" for index in range(10)]
    groups = pd.cut(probabilities, bins=edges, labels=labels, include_lowest=True)
    counts = groups.value_counts().reindex(labels, fill_value=0)
    return tuple(labels), tuple(float(value) for value in counts.tolist())


def _class_counts(frame: pd.DataFrame) -> tuple[tuple[str, ...], tuple[float, ...]]:
    if frame.empty:
        return (), ()
    labels = (PREDICTED_PURCHASE, PREDICTED_NO_PURCHASE)
    counts = tuple(float(frame["Predicted purchase class"].eq(label).sum()) for label in labels)
    return labels, counts


def _sales_bins(amounts: pd.Series) -> tuple[tuple[str, ...], tuple[float, ...]]:
    if amounts.empty:
        return (), ()
    values = amounts.to_numpy(dtype=float)
    if np.allclose(values, values[0]):
        return (f"{values[0]:,.2f}",), (float(values.size),)
    counts, edges = np.histogram(values, bins=8)
    labels = tuple(f"{edges[index]:,.0f} to {edges[index + 1]:,.0f}" for index in range(len(counts)))
    return labels, tuple(float(value) for value in counts)


def _top_customers(frame: pd.DataFrame) -> tuple[tuple[str, ...], tuple[float, ...]]:
    if frame.empty:
        return (), ()
    top = frame.head(10)
    return tuple(top["Customer ID"].astype(str)), tuple(float(value) for value in top["Predicted future sales"])


def _segments(
    frame: pd.DataFrame | None,
    predictions: pd.DataFrame,
) -> tuple[tuple[str, ...], tuple[float, ...], str | None]:
    if frame is None or predictions.empty or "segment" not in frame.columns or "customer_id" not in frame.columns:
        return (), (), None
    customers = frame.loc[:, ["customer_id", "segment"]].copy()
    customers["customer_id"] = customers["customer_id"].astype("string").str.strip()
    customers["segment"] = customers["segment"].astype("string").str.strip()
    customers = customers.loc[customers["customer_id"].notna() & customers["customer_id"].ne("")]
    if customers.empty:
        return (), (), None
    distinct = customers.groupby("customer_id", sort=False)["segment"].nunique(dropna=True)
    if int((distinct > 1).sum()):
        return (), (), "Segment totals are omitted because at least one customer id has more than one segment."
    mapping = customers.groupby("customer_id", sort=False)["segment"].first()
    labelled = predictions.copy()
    labelled["segment"] = labelled["Customer ID"].map(mapping)
    labelled = labelled.loc[labelled["segment"].notna() & labelled["segment"].ne("")]
    if labelled.empty:
        return (), (), None
    totals = labelled.groupby("segment", sort=False)["Predicted future sales"].sum().sort_values(ascending=False)
    return tuple(str(label) for label in totals.index), tuple(float(value) for value in totals.tolist()), None


def _selected_comparison(rows: tuple[object, ...], selected: str | None) -> object | None:
    for row in rows:
        if getattr(row, "model", None) == selected and getattr(row, "eligible", False):
            return row
    return None


def _label(model: str | None) -> str | None:
    if model is None:
        return None
    return _MODEL_LABELS.get(model, model)


def _mean(values: pd.Series) -> float | None:
    numeric = pd.to_numeric(values, errors="coerce").dropna()
    if numeric.empty:
        return None
    return float(numeric.mean())


def _subset_token(customer_ids: tuple[str, ...] | None) -> str:
    if customer_ids is None:
        return "all"
    cleaned = tuple(sorted({item.strip() for item in customer_ids if str(item).strip()}))
    if not cleaned:
        return "none"
    return ",".join(cleaned)


def _engine_ids(customer_ids: tuple[str, ...] | None) -> tuple[str, ...] | None:
    if customer_ids is None:
        return None
    return tuple(sorted({item.strip() for item in customer_ids if str(item).strip()}))


def _empty_purchase(notes: tuple[str, ...]) -> PurchasePresentation:
    return PurchasePresentation(
        matched=0,
        purchasers=0,
        non_purchasers=0,
        average_probability=None,
        positive_proportion=None,
        selected_label=None,
        validation_f1=None,
        holdout_accuracy=None,
        holdout_precision=None,
        holdout_recall=None,
        holdout_f1=None,
        holdout_roc_auc=None,
        holdout_average_precision=None,
        table=pd.DataFrame(),
        confusion=pd.DataFrame(),
        probability_bins=(),
        probability_counts=(),
        class_labels=(),
        class_counts=(),
        holdout_labels=(),
        holdout_counts=(),
        csv="",
        notes=notes,
    )


def _empty_value(notes: tuple[str, ...]) -> ValuePresentation:
    return ValuePresentation(
        matched=0,
        total_predicted_sales=None,
        average_predicted_sales=None,
        median_predicted_sales=None,
        zero_predictions=0,
        selected_label=None,
        validation_wape=None,
        holdout_mae=None,
        holdout_rmse=None,
        holdout_wape=None,
        holdout_mape=None,
        holdout_r2=None,
        table=pd.DataFrame(),
        sales_bins=(),
        sales_counts=(),
        top_labels=(),
        top_sales=(),
        segment_labels=(),
        segment_sales=(),
        segment_note=None,
        csv="",
        notes=notes,
    )
