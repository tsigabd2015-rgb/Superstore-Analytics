"""Probability, threshold, and ranking checks for customer models.

These functions score arrays the caller already produced. They do not fit a
purchase model and they do not see a final holdout unless the caller passes
those rows in on purpose.
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss

from src.predictive.types import ProbabilityReliability, RankingAssessment, ThresholdAssessment

_THRESHOLDS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
_RANK_FRACTIONS = (0.1, 0.2)
_CLIP = 1e-6


def probability_reliability(
    actual: object,
    probabilities: object,
    *,
    calibrated: bool,
) -> ProbabilityReliability:
    """Score probabilities with Brier score, log loss, and calibration error.

    Args:
        actual: Labels of 0 or 1.
        probabilities: Scores for class 1, aligned to ``actual``.
        calibrated: Whether a calibrator was fit on earlier training rows.

    Returns:
        Scores, or missing values when the sample cannot support them.
    """
    labels, scores = _aligned(actual, probabilities)
    count = int(labels.size)
    if count == 0 or not np.isfinite(scores).all():
        return ProbabilityReliability(count, None, None, None, calibrated, "Probability scores need a non-empty finite sample.")
    clipped = np.clip(scores, _CLIP, 1 - _CLIP)
    brier = float(brier_score_loss(labels, clipped))
    loss = None
    if len(set(labels.tolist())) >= 2:
        loss = float(log_loss(labels, clipped, labels=[0, 1]))
    error = _calibration_error(labels, clipped)
    note = "Brier score and log loss use the predicted probabilities. A lower score is better."
    if loss is None:
        note = "Log loss is unavailable because the labels contain one class."
    return ProbabilityReliability(count, brier, loss, error, calibrated, note)


def threshold_comparison(actual: object, probabilities: object) -> tuple[ThresholdAssessment, ...]:
    """Score fixed thresholds. The reporting row maximises balanced accuracy.

    Ties keep the threshold closer to 0.5. That row is a display choice for
    the predicted class. It is not a claim that one threshold fits every use.
    """
    labels, scores = _aligned(actual, probabilities)
    if labels.size == 0 or len(set(labels.tolist())) < 2:
        return ()
    rows = [_threshold_row(labels, scores, threshold, chosen=False) for threshold in _THRESHOLDS]
    best = max(
        rows,
        key=lambda row: (
            -1 if row.balanced_accuracy is None else row.balanced_accuracy,
            -abs(row.threshold - 0.5),
        ),
    )
    return tuple(
        ThresholdAssessment(
            threshold=row.threshold,
            precision=row.precision,
            recall=row.recall,
            f1=row.f1,
            specificity=row.specificity,
            balanced_accuracy=row.balanced_accuracy,
            predicted_positive_rate=row.predicted_positive_rate,
            reporting_choice=row.threshold == best.threshold,
        )
        for row in rows
    )


def reporting_threshold(rows: tuple[ThresholdAssessment, ...]) -> float:
    """Return the display threshold, or 0.5 when no comparison exists."""
    for row in rows:
        if row.reporting_choice:
            return row.threshold
    return 0.5


def ranking_assessments(
    actual: object,
    probabilities: object,
    customer_ids: object,
) -> tuple[RankingAssessment, ...]:
    """Rank customers by probability and score the top 10 percent and 20 percent.

    Ties at the cutoff are included. Equal scores therefore widen the slice
    and the lift moves toward 1. The result is not a causal marketing effect.
    """
    labels, scores = _aligned(actual, probabilities)
    ids = [str(value) for value in np.asarray(customer_ids).tolist()]
    if len(ids) != int(labels.size):
        return tuple(_empty_rank(fraction, "Customer ids must align with the scores.") for fraction in _RANK_FRACTIONS)
    return tuple(_rank_slice(labels, scores, ids, fraction) for fraction in _RANK_FRACTIONS)


def platt_scale(
    calibration_actual: object,
    calibration_probability: object,
    target_probability: object,
) -> np.ndarray | None:
    """Fit a sigmoid on a calibration sample and apply it to target scores.

    Returns ``None`` when the calibration sample has one class or fewer than
    30 rows. The caller must keep the final holdout out of that sample.
    """
    labels, scores = _aligned(calibration_actual, calibration_probability)
    target = _scores(target_probability)
    if labels.size < 30 or len(set(labels.tolist())) < 2 or target.size == 0:
        return None
    logits = _logit(scores).reshape(-1, 1)
    model = LogisticRegression(max_iter=200, random_state=0)
    model.fit(logits, labels.astype(int))
    return model.predict_proba(_logit(target).reshape(-1, 1))[:, 1]


def _threshold_row(labels: np.ndarray, scores: np.ndarray, threshold: float, *, chosen: bool) -> ThresholdAssessment:
    predicted = (scores >= threshold).astype(int)
    true_positive = int(((labels == 1) & (predicted == 1)).sum())
    false_positive = int(((labels == 0) & (predicted == 1)).sum())
    true_negative = int(((labels == 0) & (predicted == 0)).sum())
    false_negative = int(((labels == 1) & (predicted == 0)).sum())
    precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else None
    recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else None
    specificity = true_negative / (true_negative + false_positive) if true_negative + false_positive else None
    if precision is None or recall is None or precision + recall == 0:
        f1 = None
    else:
        f1 = 2 * precision * recall / (precision + recall)
    balanced = None if recall is None or specificity is None else (recall + specificity) / 2
    return ThresholdAssessment(
        threshold=threshold,
        precision=precision,
        recall=recall,
        f1=f1,
        specificity=specificity,
        balanced_accuracy=balanced,
        predicted_positive_rate=float(predicted.mean()),
        reporting_choice=chosen,
    )


def _rank_slice(labels: np.ndarray, scores: np.ndarray, ids: list[str], fraction: float) -> RankingAssessment:
    count = int(labels.size)
    minimum = int(np.floor(count * fraction))
    prevalence = float(labels.mean()) if count else 0.0
    if minimum < 1:
        return _empty_rank(fraction, "The population is too small for this top slice.", count)
    if prevalence == 0 or len(set(labels.tolist())) < 2:
        return _empty_rank(fraction, "Lift is unavailable because the population has one class.", count)
    order = sorted(range(count), key=lambda index: (-float(scores[index]), ids[index]))
    cutoff = float(scores[order[minimum - 1]])
    chosen = [index for index in order if float(scores[index]) >= cutoff]
    selected = labels[np.asarray(chosen, dtype=int)]
    precision = float(selected.mean()) if selected.size else None
    recall = float(selected.sum() / labels.sum()) if labels.sum() else None
    lift = None if precision is None or prevalence == 0 else precision / prevalence
    note = None
    if len(chosen) > minimum:
        note = "Customers tied at the cutoff are included, so this slice is wider than the exact percentage."
    if np.allclose(scores, scores[0]):
        note = "Every score is tied, so the slice does not separate customers. Lift near 1 is expected."
    return RankingAssessment(fraction, count, len(chosen), precision, recall, lift, note)


def _empty_rank(fraction: float, note: str, count: int = 0) -> RankingAssessment:
    return RankingAssessment(fraction, count, 0, None, None, None, note)


def _calibration_error(labels: np.ndarray, scores: np.ndarray) -> float | None:
    if labels.size < 5 or len(set(labels.tolist())) < 2:
        return None
    edges = np.linspace(0, 1, 6)
    total = 0.0
    weight = 0
    for start, stop in zip(edges[:-1], edges[1:], strict=True):
        if stop == 1:
            mask = (scores >= start) & (scores <= stop)
        else:
            mask = (scores >= start) & (scores < stop)
        if not bool(mask.any()):
            continue
        total += float(mask.sum()) * abs(float(scores[mask].mean()) - float(labels[mask].mean()))
        weight += int(mask.sum())
    if weight == 0:
        return None
    return total / weight


def _aligned(actual: object, probabilities: object) -> tuple[np.ndarray, np.ndarray]:
    labels = np.asarray(actual, dtype=int)
    scores = _scores(probabilities)
    if labels.shape != scores.shape:
        return np.asarray([], dtype=int), np.asarray([], dtype=float)
    return labels, scores


def _scores(probabilities: object) -> np.ndarray:
    return np.asarray(probabilities, dtype=float)


def _logit(scores: np.ndarray) -> np.ndarray:
    clipped = np.clip(scores, _CLIP, 1 - _CLIP)
    return np.log(clipped / (1 - clipped))
