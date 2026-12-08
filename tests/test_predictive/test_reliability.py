"""Commercial reliability gates. These tests do not refit the customer models."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.predictive.forecasting import forecast_monthly_sales
from src.predictive.reliability import (
    EXPERIMENTAL,
    INSUFFICIENT,
    NOT_RECOMMENDED,
    RELIABLE,
    PurchaseReliabilityPolicy,
    SalesReliabilityPolicy,
    ValueReliabilityPolicy,
    _purchase_status,
    _sales_status,
    _value_status,
    run_summary,
    validation_summary,
)
from src.predictive.types import (
    ForecastConfiguration,
    ProductDemandForecast,
    ProductEligibility,
    ProductHoldoutResult,
    ProductModelScore,
)
from src.predictive.reliability import assess_product_catalog
import pandas as pd


def test_validation_summary_uses_the_metric_direction_and_skips_missing_scores() -> None:
    lower = validation_summary((0.2, None, 0.4), (0.5, 0.1, 0.3), metric="WAPE", higher_is_better=False)
    higher = validation_summary((0.4, 0.2), (0.3, 0.3), metric="Average precision", higher_is_better=True)
    assert lower.mean == pytest.approx(0.3)
    assert lower.median == pytest.approx(0.3)
    assert lower.minimum == pytest.approx(0.2)
    assert lower.maximum == pytest.approx(0.4)
    assert lower.window_count == 2
    assert lower.windows_beating_baseline == 1
    assert higher.windows_beating_baseline == 1
    assert higher.share_beating_baseline == pytest.approx(0.5)
    empty = validation_summary((None, None), (1.0, 1.0), metric="WAPE", higher_is_better=False)
    assert empty.mean is None
    assert empty.window_count == 0


def test_sales_gates_separate_reliable_experimental_and_not_recommended() -> None:
    rules = SalesReliabilityPolicy()
    summary = validation_summary((0.10,) * 8, (0.30,) * 8, metric="WAPE", higher_is_better=False)
    seasonal = validation_summary((0.10,) * 8, (0.20,) * 8, metric="WAPE", higher_is_better=False)
    reliable, _ = _sales_status(
        rules,
        observed=36,
        horizon=6,
        selected="ridge_trend_season",
        summary=summary,
        seasonal_summary=seasonal,
        holdout=0.12,
        naive_holdout=0.40,
        seasonal_holdout=0.22,
        filled=False,
    )
    assert reliable == RELIABLE
    experimental, experimental_reason = _sales_status(
        rules,
        observed=36,
        horizon=6,
        selected="ridge_trend_season",
        summary=summary,
        seasonal_summary=seasonal,
        holdout=0.30,
        naive_holdout=0.40,
        seasonal_holdout=0.22,
        filled=False,
    )
    assert experimental == EXPERIMENTAL
    assert "0.300" in experimental_reason
    rejected, rejected_reason = _sales_status(
        rules,
        observed=36,
        horizon=6,
        selected="ridge_trend_season",
        summary=summary,
        seasonal_summary=seasonal,
        holdout=0.55,
        naive_holdout=0.40,
        seasonal_holdout=0.22,
        filled=False,
    )
    assert rejected == NOT_RECOMMENDED
    assert "naive" in rejected_reason
    missing, _ = _sales_status(
        rules,
        observed=8,
        horizon=6,
        selected=None,
        summary=validation_summary((), None, metric="WAPE", higher_is_better=False),
        seasonal_summary=validation_summary((), None, metric="WAPE", higher_is_better=False),
        holdout=None,
        naive_holdout=None,
        seasonal_holdout=None,
        filled=False,
    )
    assert missing == INSUFFICIENT


def test_purchase_reliability_requires_ranking_not_f1() -> None:
    rules = PurchaseReliabilityPolicy()
    strong = validation_summary((0.40,) * 8, (0.20,) * 8, metric="Average precision", higher_is_better=True)
    reliable, reason = _purchase_status(
        rules,
        selected="logistic_regression",
        summary=strong,
        baseline_mean=0.20,
        holdout_ap=0.45,
        prevalence=0.30,
        holdout_auc=0.74,
        lift_10=1.80,
        lift_20=1.40,
        calibration_error=0.04,
        positive_gap=0.05,
    )
    assert reliable == RELIABLE
    assert "F1" not in reason
    weak, weak_reason = _purchase_status(
        rules,
        selected="random_forest",
        summary=strong,
        baseline_mean=0.20,
        holdout_ap=0.55,
        prevalence=0.54,
        holdout_auc=0.52,
        lift_10=1.02,
        lift_20=0.99,
        calibration_error=0.18,
        positive_gap=0.60,
    )
    assert weak == NOT_RECOMMENDED
    assert "top-10% lift" in weak_reason
    partial, _ = _purchase_status(
        rules,
        selected="logistic_regression",
        summary=strong,
        baseline_mean=0.20,
        holdout_ap=0.45,
        prevalence=0.30,
        holdout_auc=0.66,
        lift_10=1.40,
        lift_20=1.20,
        calibration_error=0.08,
        positive_gap=0.10,
    )
    assert partial == EXPERIMENTAL


def test_future_sales_validation_win_does_not_make_a_weak_holdout_reliable() -> None:
    rules = ValueReliabilityPolicy()
    summary = validation_summary((1.2,) * 8, (1.8,) * 8, metric="WAPE", higher_is_better=False)
    status, reason = _value_status(
        rules,
        selected="random_forest",
        summary=summary,
        holdout=1.27,
        baseline_holdout=1.40,
        r2=-0.03,
        zero_share=0.67,
    )
    assert status == NOT_RECOMMENDED
    assert "1.270" in reason
    useful, _ = _value_status(
        rules,
        selected="ridge",
        summary=validation_summary((0.30,) * 8, (0.50,) * 8, metric="WAPE", higher_is_better=False),
        holdout=0.35,
        baseline_holdout=0.55,
        r2=0.40,
        zero_share=0.20,
    )
    assert useful == RELIABLE


def test_product_reliability_does_not_apply_one_product_to_the_catalog() -> None:
    catalog = assess_product_catalog(_catalog())
    assert catalog.status == EXPERIMENTAL
    assert "does not make the other products reliable" in catalog.reason
    statuses = {item.product_id: item.result.status for item in catalog.products}
    assert statuses["good"] == RELIABLE
    assert statuses["weak"] == NOT_RECOMMENDED
    assert statuses["short"] == INSUFFICIENT
    record = run_summary(next(item.result for item in catalog.products if item.product_id == "weak"))
    assert record.status == NOT_RECOMMENDED
    assert record.primary_metric == "Holdout WAPE"


def test_a_selected_naive_forecast_is_not_labelled_reliable() -> None:
    frame = pd.DataFrame(
        {
            "order_date": pd.date_range("2024-01-01", periods=30, freq="MS"),
            "sales": [4.0] * 30,
        }
    )
    forecast = forecast_monthly_sales(frame, horizon=1, min_train=12)
    from src.predictive.reliability import assess_monthly_forecast

    judged = assess_monthly_forecast(forecast)
    assert forecast.selected_model == "naive"
    assert judged.status != RELIABLE
    assert any(item.model == "naive" for item in forecast.reference_holdouts)


def test_reliability_rules_do_not_embed_a_sample_extract() -> None:
    source = Path("src/predictive/reliability.py").read_text(encoding="utf-8")
    assert "Superstore" not in source
    assert "0.513" not in source
    assert "1.273" not in source


def _catalog() -> ProductDemandForecast:
    configuration = ForecastConfiguration(1, 12, 1, 4, False, False, "WAPE")
    good = _score("good", "ridge", 0.10, 6, selected=True)
    good_naive = _score("good", "naive", 0.40, 6, selected=False)
    weak = _score("weak", "naive", 0.90, 6, selected=True)
    weak_base = _score("weak", "seasonal_naive", 0.80, 6, selected=False)
    return ProductDemandForecast(
        status="forecast",
        configuration=configuration,
        forecasts=pd.DataFrame(),
        history=pd.DataFrame(),
        model_scores=(good, good_naive, weak, weak_base),
        selections=(),
        holdouts=(
            ProductHoldoutResult("good", "Good", "ridge", ("2024-06-01",), 1.0, 1.0, 0.10, None, None, 0.20, None),
            ProductHoldoutResult("weak", "Weak", "naive", ("2024-06-01",), 5.0, 5.0, 0.90, None, None, 0.80, None),
        ),
        eligibility=(
            _eligible("good", "Good", 24),
            _eligible("weak", "Weak", 24),
            ProductEligibility(
                "short",
                "Short",
                None,
                None,
                3,
                "2024-01-01",
                "2024-03-01",
                3.0,
                (),
                0,
                None,
                False,
                "insufficient_history",
                "3 observed months are too short.",
                None,
            ),
        ),
        identity_conflicts=(),
        excluded_line_count=0,
        undated_quantity=None,
        forecast_product_count=2,
        predicted_quantity_total=4.0,
        warnings=(),
    )


def _score(product_id: str, model: str, wape: float, windows: int, *, selected: bool) -> ProductModelScore:
    return ProductModelScore(
        product_id,
        product_id.title(),
        model,
        True,
        selected,
        windows,
        wape,
        wape,
        1.0,
        1.0,
        None,
        None,
        None,
    )


def _eligible(product_id: str, name: str, months: int) -> ProductEligibility:
    return ProductEligibility(
        product_id,
        name,
        None,
        None,
        months,
        "2024-01-01",
        "2024-12-01",
        10.0,
        (),
        0,
        None,
        True,
        "eligible",
        None,
        None,
    )
