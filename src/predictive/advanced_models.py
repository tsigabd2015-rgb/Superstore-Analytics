"""Optional gradient-boosting models.

XGBoost, LightGBM, and CatBoost are used only when that package imports.
The rest of the platform still runs when none of them is installed. Parameters
below are a two-point search. The search uses an earlier slice of the rows passed to ``fit_regressor`` or
``fit_classifier``. For a monthly series each row is one month, oldest first.
For customer snapshots, pass ``groups`` so the cut follows whole snapshot
dates. Callers must pass training rows only. The final holdout date is not a
valid tuning group.

No class weights are applied. Balanced weights are not assumed to improve
probability calibration. Every fit uses one CPU thread and a fixed seed.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

BOOSTED_REGRESSORS: tuple[str, ...] = ("xgboost", "lightgbm", "catboost")
BOOSTED_CLASSIFIERS: tuple[str, ...] = ("xgboost", "lightgbm", "catboost")
RANDOM_SEED = 0
MIN_TUNING_ROWS = 30

_REGRESSION_CANDIDATES: dict[str, tuple[dict[str, float | int], ...]] = {
    "xgboost": (
        {"n_estimators": 40, "max_depth": 2, "learning_rate": 0.1, "subsample": 0.9, "colsample_bytree": 0.9, "min_child_weight": 1, "reg_alpha": 0.0, "reg_lambda": 1.0},
        {"n_estimators": 80, "max_depth": 3, "learning_rate": 0.05, "subsample": 0.8, "colsample_bytree": 0.8, "min_child_weight": 2, "reg_alpha": 0.0, "reg_lambda": 1.0},
    ),
    "lightgbm": (
        {"n_estimators": 40, "num_leaves": 7, "max_depth": 2, "learning_rate": 0.1, "subsample": 0.9, "colsample_bytree": 0.9, "min_child_samples": 5, "reg_lambda": 1.0},
        {"n_estimators": 80, "num_leaves": 15, "max_depth": 3, "learning_rate": 0.05, "subsample": 0.8, "colsample_bytree": 0.8, "min_child_samples": 8, "reg_lambda": 1.0},
    ),
    "catboost": (
        {"iterations": 40, "depth": 2, "learning_rate": 0.1, "l2_leaf_reg": 3.0},
        {"iterations": 80, "depth": 4, "learning_rate": 0.05, "l2_leaf_reg": 5.0},
    ),
}
_CLASSIFICATION_CANDIDATES = _REGRESSION_CANDIDATES


@dataclass(frozen=True)
class FittedBoostingModel:
    """One fitted estimator and the parameter set chosen on earlier rows."""

    name: str
    estimator: object
    parameters: dict[str, float | int]
    fit_seconds: float


def package_availability() -> dict[str, str | None]:
    """Return ``None`` when a package imports, otherwise the reason it does not."""
    return {name: _import_failure(name) for name in BOOSTED_REGRESSORS}


def available_regressors() -> tuple[str, ...]:
    """Regressor names whose packages import."""
    status = package_availability()
    return tuple(name for name in BOOSTED_REGRESSORS if status[name] is None)


def available_classifiers() -> tuple[str, ...]:
    """Classifier names whose packages import."""
    return available_regressors()


def availability_note(name: str) -> str:
    """Explain a missing package in model-comparison language."""
    reason = package_availability().get(name)
    if reason is None:
        return f"{name} is installed."
    return f"{name} is not available. {reason}"


def fit_regressor(
    name: str,
    features: np.ndarray,
    target: np.ndarray,
    *,
    groups: np.ndarray | None = None,
    parameters: dict[str, float | int] | None = None,
    max_configurations: int = 2,
) -> FittedBoostingModel:
    """Fit one regressor.

    ``groups`` identifies snapshot dates. A date is entirely in the tuning
    prefix or entirely in the tuning tail. ``parameters`` skips that search,
    which is how a final refit reuses a choice made before the holdout.
    """
    _require(name)
    started = time.perf_counter()
    values = np.asarray(target, dtype=float)
    chosen = dict(parameters) if parameters is not None else _select_parameters(
        name, features, values, classification=False, groups=groups, max_configurations=max_configurations
    )
    estimator = _fit_or_constant(_regressor(name, chosen), features, values, values.mean())
    return FittedBoostingModel(name, estimator, chosen, time.perf_counter() - started)


def fit_classifier(
    name: str,
    features: np.ndarray,
    target: np.ndarray,
    *,
    groups: np.ndarray | None = None,
    parameters: dict[str, float | int] | None = None,
    max_configurations: int = 2,
) -> FittedBoostingModel:
    """Fit one classifier. Probabilities are unweighted. Tuning stays inside ``features``."""
    _require(name)
    started = time.perf_counter()
    labels = np.asarray(target, dtype=int)
    chosen = dict(parameters) if parameters is not None else _select_parameters(
        name, features, labels, classification=True, groups=groups, max_configurations=max_configurations
    )
    estimator = _fit_or_constant(_classifier(name, chosen), features, labels, float(labels.mean()))
    return FittedBoostingModel(name, estimator, chosen, time.perf_counter() - started)


def select_regressor_parameters(
    name: str,
    features: np.ndarray,
    target: np.ndarray,
    *,
    groups: np.ndarray | None = None,
    max_configurations: int = 2,
) -> dict[str, float | int]:
    """Choose regressor parameters without fitting the returned model."""
    _require(name)
    return _select_parameters(
        name,
        features,
        np.asarray(target, dtype=float),
        classification=False,
        groups=groups,
        max_configurations=max_configurations,
    )


def select_classifier_parameters(
    name: str,
    features: np.ndarray,
    target: np.ndarray,
    *,
    groups: np.ndarray | None = None,
    max_configurations: int = 2,
) -> dict[str, float | int]:
    """Choose classifier parameters without fitting the returned model."""
    _require(name)
    return _select_parameters(
        name,
        features,
        np.asarray(target, dtype=int),
        classification=True,
        groups=groups,
        max_configurations=max_configurations,
    )


def predict_regressor(fitted: FittedBoostingModel, features: np.ndarray) -> np.ndarray:
    """Predict with a fitted regressor."""
    return np.asarray(fitted.estimator.predict(features), dtype=float)


def predict_probabilities(fitted: FittedBoostingModel, features: np.ndarray) -> np.ndarray:
    """Return the probability of class 1."""
    probabilities = fitted.estimator.predict_proba(features)
    classes = [int(value) for value in list(fitted.estimator.classes_)]
    return np.asarray(probabilities[:, classes.index(1)], dtype=float)


def tuning_split(row_count: int, groups: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray] | None:
    """Earlier indices used to fit a candidate, and the later indices used to score it.

    With no groups, each row is one time point and the cut is the first 80
    percent of rows. With groups, the cut is the first 80 percent of group
    values in first-seen order, and every row of a group stays together.
    ``None`` means the smaller documented parameter set is used as-is.
    """
    if groups is not None and len(np.asarray(groups)) != row_count:
        raise ValueError("Tuning groups must have one value per training row.")
    if row_count < MIN_TUNING_ROWS:
        return None
    if groups is None:
        cut = max(MIN_TUNING_ROWS // 2, int(row_count * 0.8))
        if cut >= row_count:
            return None
        index = np.arange(row_count)
        return index[:cut], index[cut:]
    labels = np.asarray(groups)
    ordered: list[object] = []
    seen: set[object] = set()
    for label in labels.tolist():
        if label not in seen:
            seen.add(label)
            ordered.append(label)
    if len(ordered) < 2:
        return None
    cut = max(1, int(len(ordered) * 0.8))
    if cut >= len(ordered):
        cut = len(ordered) - 1
    training_labels = set(ordered[:cut])
    train_index = np.flatnonzero([label in training_labels for label in labels.tolist()])
    valid_index = np.flatnonzero([label not in training_labels for label in labels.tolist()])
    if train_index.size == 0 or valid_index.size == 0:
        return None
    return train_index, valid_index


def _select_parameters(
    name: str,
    features: np.ndarray,
    target: np.ndarray,
    *,
    classification: bool,
    groups: np.ndarray | None = None,
    max_configurations: int = 2,
) -> dict[str, float | int]:
    candidates = _CLASSIFICATION_CANDIDATES[name] if classification else _REGRESSION_CANDIDATES[name]
    candidates = candidates[: max(1, max_configurations)]
    if len(candidates) == 1:
        return dict(candidates[0])
    split = tuning_split(len(features), groups)
    if split is None:
        return dict(candidates[0])
    train_index, valid_index = split
    train_x, valid_x = features[train_index], features[valid_index]
    train_y, valid_y = target[train_index], target[valid_index]
    if classification and (len(set(train_y.tolist())) < 2 or len(set(valid_y.tolist())) < 2):
        return dict(candidates[0])
    best = dict(candidates[0])
    best_score = None
    for candidate in candidates:
        estimator = _classifier(name, candidate) if classification else _regressor(name, candidate)
        try:
            estimator.fit(train_x, train_y)
        except Exception as exc:
            if not _constant_feature_failure(exc):
                raise
            continue
        if classification:
            classes = [int(value) for value in list(estimator.classes_)]
            if 1 not in classes:
                continue
            scores = estimator.predict_proba(valid_x)[:, classes.index(1)]
            value = _average_precision(valid_y, scores)
            better = best_score is None or value > best_score
        else:
            predicted = np.asarray(estimator.predict(valid_x), dtype=float)
            value = _mae(valid_y, predicted)
            better = best_score is None or value < best_score
        if better:
            best = dict(candidate)
            best_score = value
    return best


def _regressor(name: str, parameters: dict[str, float | int]) -> object:
    if name == "xgboost":
        from xgboost import XGBRegressor

        return XGBRegressor(objective="reg:squarederror", random_state=RANDOM_SEED, n_jobs=1, tree_method="hist", **parameters)
    if name == "lightgbm":
        from lightgbm import LGBMRegressor

        return LGBMRegressor(objective="regression", random_state=RANDOM_SEED, n_jobs=1, verbosity=-1, force_col_wise=True, **parameters)
    from catboost import CatBoostRegressor

    return CatBoostRegressor(loss_function="RMSE", random_seed=RANDOM_SEED, verbose=False, allow_writing_files=False, **parameters)


def _classifier(name: str, parameters: dict[str, float | int]) -> object:
    if name == "xgboost":
        from xgboost import XGBClassifier

        return XGBClassifier(objective="binary:logistic", random_state=RANDOM_SEED, n_jobs=1, tree_method="hist", **parameters)
    if name == "lightgbm":
        from lightgbm import LGBMClassifier

        return LGBMClassifier(objective="binary", random_state=RANDOM_SEED, n_jobs=1, verbosity=-1, force_col_wise=True, **parameters)
    from catboost import CatBoostClassifier

    return CatBoostClassifier(loss_function="Logloss", random_seed=RANDOM_SEED, verbose=False, allow_writing_files=False, **parameters)


def _require(name: str) -> None:
    reason = package_availability().get(name)
    if reason is not None or name not in BOOSTED_REGRESSORS:
        raise ValueError(availability_note(name) if name in BOOSTED_REGRESSORS else f"Unknown boosting model: {name}")


def _import_failure(name: str) -> str | None:
    try:
        if name == "xgboost":
            import xgboost  # noqa: F401
        elif name == "lightgbm":
            import lightgbm  # noqa: F401
        else:
            import catboost  # noqa: F401
    except Exception as exc:
        return f"The import failed: {exc.__class__.__name__}: {exc}"
    return None


class _ConstantModel:
    """Prediction used when every training feature is constant."""

    def __init__(self, value: float, *, classification: bool) -> None:
        self.value = float(value)
        self.classification = classification
        self.classes_ = np.asarray([0, 1])

    def predict(self, features: np.ndarray) -> np.ndarray:
        return np.repeat(self.value, len(features))

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        probability = min(max(self.value, 0.0), 1.0)
        column = np.repeat(probability, len(features))
        return np.column_stack([1 - column, column])


def _fit_or_constant(estimator: object, features: np.ndarray, target: np.ndarray, fallback: float) -> object:
    try:
        estimator.fit(features, target)
    except Exception as exc:
        if not _constant_feature_failure(exc):
            raise
        return _ConstantModel(fallback, classification=hasattr(estimator, "predict_proba"))
    return estimator


def _constant_feature_failure(exc: Exception) -> bool:
    text = str(exc).lower()
    return "constant" in text or "ignored" in text


def _mae(actual: np.ndarray, predicted: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(actual, dtype=float) - predicted)))


def _average_precision(actual: np.ndarray, scores: np.ndarray) -> float:
    from sklearn.metrics import average_precision_score

    return float(average_precision_score(actual, scores))
