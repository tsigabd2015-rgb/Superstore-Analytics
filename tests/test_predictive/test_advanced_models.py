"""Optional boosting models. Missing packages stay out of the comparison."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.predictive.advanced_models import (
    availability_note,
    available_regressors,
    fit_classifier,
    fit_regressor,
    package_availability,
    predict_probabilities,
    predict_regressor,
    tuning_split,
)
from src.predictive.customer_models import _raw_purchase_probabilities
from src.predictive.forecasting import forecast_monthly_sales
from src.predictive.forecasting_models import can_train, forecast_candidates, forecast_model
from src.predictive.reliability import RELIABLE, assess_monthly_forecast


def test_missing_package_is_reported_and_not_trained() -> None:
    def missing(name: str) -> str | None:
        return None if name != "xgboost" else "The import failed: ModuleNotFoundError: xgboost"

    monkey = pytest.MonkeyPatch()
    monkey.setattr("src.predictive.advanced_models.package_availability", lambda: {name: missing(name) for name in ("xgboost", "lightgbm", "catboost")})
    monkey.setattr("src.predictive.forecasting_models.package_availability", lambda: {name: missing(name) for name in ("xgboost", "lightgbm", "catboost")})
    try:
        assert "not available" in availability_note("xgboost")
        assert can_train("xgboost", 40, 12) is False
        assert "xgboost" in forecast_candidates()
    finally:
        monkey.undo()


def test_factories_are_reproducible_and_reject_an_unknown_name() -> None:
    if "xgboost" not in available_regressors():
        pytest.skip("XGBoost is not installed in this environment.")
    features = np.column_stack([np.linspace(0, 1, 40), np.linspace(1, 0, 40)])
    target = features[:, 0] * 3 + 1
    labels = (features[:, 0] > 0.5).astype(int)
    first = fit_regressor("xgboost", features, target)
    second = fit_regressor("xgboost", features, target)
    assert first.parameters == second.parameters
    assert np.allclose(predict_regressor(first, features), predict_regressor(second, features))
    classifier = fit_classifier("xgboost", features, labels)
    probabilities = predict_probabilities(classifier, features)
    assert probabilities.shape == (40,)
    assert np.isfinite(probabilities).all()
    assert ((probabilities >= 0) & (probabilities <= 1)).all()
    with pytest.raises(ValueError):
        fit_regressor("not-a-model", features, target)


def test_regression_accepts_an_imputed_matrix_and_classification_needs_both_classes() -> None:
    if "lightgbm" not in available_regressors():
        pytest.skip("LightGBM is not installed in this environment.")
    features = np.array([[0.0, 1.0], [1.0, 0.0], [0.5, 0.5]] * 12, dtype=float)
    target = np.array([1.0, 2.0, 1.5] * 12)
    fitted = fit_regressor("lightgbm", features, target)
    predicted = predict_regressor(fitted, features[:2])
    assert predicted.shape == (2,)
    assert np.isfinite(predicted).all()
    labels = np.array([0, 1] * 18)
    classifier = fit_classifier("lightgbm", features, labels)
    scores = predict_probabilities(classifier, features[:4])
    assert len(scores) == 4


def test_recursive_forecast_does_not_read_future_actuals() -> None:
    if "catboost" not in available_regressors():
        pytest.skip("CatBoost is not installed in this environment.")
    history = np.arange(1, 31, dtype=float)
    periods = pd.Series(pd.date_range("2020-01-01", periods=30, freq="MS").strftime("%Y-%m-%d"))
    future = pd.Series(pd.date_range("2022-07-01", periods=2, freq="MS").strftime("%Y-%m-%d"))
    first = forecast_model("catboost", history, periods, future, season_length=12, non_negative=False)
    second = forecast_model("catboost", history, periods, future, season_length=12, non_negative=False)
    assert len(first) == 2
    assert np.allclose(first, second)
    changed = forecast_model("catboost", history[:-1], periods.iloc[:-1], future, season_length=12, non_negative=False)
    assert not np.allclose(first, changed)


def test_boosting_candidates_use_the_same_holdout_rule_as_the_existing_models() -> None:
    frame = pd.DataFrame(
        {
            "order_date": pd.date_range("2020-01-01", periods=36, freq="MS"),
            "sales": np.linspace(10, 40, 36),
        }
    )
    result = forecast_monthly_sales(frame, horizon=1, min_train=12)
    names = {item.model for item in result.comparison}
    assert {"naive", "seasonal_naive", "ridge_trend_season", "ridge_lags", "forest_lags"} <= names
    for name in available_regressors():
        assert name in names
    assert result.final_holdout is not None
    assert result.selected_model is not None
    judged = assess_monthly_forecast(result)
    assert judged.status in {RELIABLE, "experimental", "insufficient_evidence", "not_recommended"}
    assert "holdout" in result.selection_reason


def test_short_training_uses_the_smaller_documented_parameter_set() -> None:
    from src.predictive.advanced_models import _select_parameters

    features = np.ones((20, 3))
    target = np.arange(20, dtype=float)
    chosen = _select_parameters("xgboost", features, target, classification=False)
    assert chosen["n_estimators"] == 40
    assert chosen["max_depth"] == 2
    longer = np.column_stack([np.linspace(0, 1, 40), np.linspace(1, 2, 40)])
    tuned = _select_parameters("lightgbm", longer, longer[:, 0] * 4, classification=False)
    assert tuned["n_estimators"] in {40, 80}
    assert "class_weight" not in tuned


def test_constant_features_do_not_stop_the_forecast() -> None:
    history = np.repeat(4.0, 30)
    periods = pd.Series(pd.date_range("2020-01-01", periods=30, freq="MS").strftime("%Y-%m-%d"))
    future = pd.Series(["2022-07-01"])
    for name in available_regressors():
        predicted = forecast_model(name, history, periods, future, season_length=12, non_negative=False)
        assert predicted.shape == (1,)
        assert np.isfinite(predicted).all()


def test_monthly_tuning_uses_an_earlier_prefix_and_snapshot_dates_stay_whole() -> None:
    train_index, valid_index = tuning_split(40, None)
    assert train_index[-1] < valid_index[0]
    assert set(train_index).isdisjoint(valid_index)
    groups = np.repeat(["2024-01", "2024-02", "2024-03", "2024-04", "2024-05"], 8)
    train_index, valid_index = tuning_split(len(groups), groups)
    train_dates = set(groups[train_index])
    valid_dates = set(groups[valid_index])
    assert train_dates.isdisjoint(valid_dates)
    assert max(train_dates) < min(valid_dates)
    assert tuning_split(40, np.repeat(["2024-01"], 40)) is None
    with pytest.raises(ValueError):
        tuning_split(5, np.array(["2024-01"]))


def test_future_forecast_parameters_are_chosen_before_the_holdout() -> None:
    if "xgboost" not in available_regressors():
        pytest.skip("XGBoost is not installed in this environment.")
    history = np.linspace(10, 40, 36)
    periods = pd.Series(pd.date_range("2020-01-01", periods=36, freq="MS").strftime("%Y-%m-%d"))
    future = pd.Series(["2023-01-01"])
    seen: dict[str, object] = {}
    original = fit_regressor

    def spy(name, features, target, groups=None, parameters=None, **kwargs):
        seen["rows"] = len(features)
        seen["parameters"] = None if parameters is None else dict(parameters)
        return original(name, features, target, groups=groups, parameters=parameters, **kwargs)

    monkey = pytest.MonkeyPatch()
    monkey.setattr("src.predictive.forecasting_models.fit_regressor", spy)
    try:
        forecast_model(
            "xgboost",
            history,
            periods,
            future,
            season_length=12,
            non_negative=False,
            tune_history=history[:30],
        )
    finally:
        monkey.undo()
    assert seen["rows"] == 36 - 12
    assert seen["parameters"] is not None
    assert seen["parameters"]["n_estimators"] in {40, 80}


def test_customer_tuning_groups_follow_snapshot_dates_and_exclude_the_holdout() -> None:
    dates = np.repeat(pd.date_range("2024-01-01", periods=6, freq="MS"), 8)
    frame = pd.DataFrame(
        {
            "observation_date": dates,
            "purchased": np.tile([0, 1], len(dates) // 2),
            "orders_in_window": np.linspace(1, 2, len(dates)),
        }
    )
    build = type("Build", (), {"feature_columns": ("orders_in_window",)})()
    seen: list[np.ndarray | None] = []
    chosen_groups: list[np.ndarray] = []

    def spy(name, features, target, groups=None, parameters=None, **kwargs):
        seen.append(None if groups is None else np.asarray(groups))
        probability = np.full(len(features), 0.4)

        class _Model:
            classes_ = np.asarray([0, 1])

            def predict_proba(self, rows):
                column = np.full(len(rows), 0.4)
                return np.column_stack([1 - column, column])

            def predict(self, rows):
                return probability[: len(rows)]

        from src.predictive.advanced_models import FittedBoostingModel

        return FittedBoostingModel(name, _Model(), {"n_estimators": 40}, 0.0)

    monkey = pytest.MonkeyPatch()
    monkey.setattr("src.predictive.customer_models.fit_classifier", spy)
    def remember_parameters(*args, **kwargs):
        chosen_groups.append(np.asarray(kwargs["groups"]))
        return {"n_estimators": 40, "max_depth": 2}

    monkey.setattr("src.predictive.customer_models.select_classifier_parameters", remember_parameters)
    try:
        _raw_purchase_probabilities("xgboost", frame, frame.iloc[:2], build)
        grouped = seen[-1]
        _raw_purchase_probabilities(
            "xgboost",
            frame,
            frame.iloc[:2],
            build,
            tune_frame=frame.loc[frame["observation_date"] < frame["observation_date"].max()],
        )
    finally:
        monkey.undo()
    assert grouped is not None
    assert len(set(grouped)) == 6
    assert seen[-1] is None
    assert len(chosen_groups) == 1
    assert "2024-06-01" not in set(chosen_groups[0])
    assert len(set(chosen_groups[0])) == 5


def test_installed_status_matches_the_import() -> None:
    status = package_availability()
    assert set(status) == {"xgboost", "lightgbm", "catboost"}
    for name, reason in status.items():
        if reason is None:
            assert name in available_regressors()
        else:
            assert name not in reason or "import failed" in reason.lower() or "not available" in availability_note(name).lower()
