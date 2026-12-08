"""Display lines for a predictive reliability result.

The status comes from the predictive reliability module. This adapter does
not fit a model and it does not import Streamlit or Plotly.
"""

from __future__ import annotations

from src.predictive.reliability import (
    CatalogReliability,
    ReliabilityResult,
    assess_future_sales,
    assess_product_catalog,
    assess_purchase,
    consistency_text,
    insufficient_result,
)
from src.predictive.types import CustomerPurchasePrediction, CustomerValuePrediction, ProductDemandForecast


def reliability_lines(result: ReliabilityResult) -> tuple[str, ...]:
    """Return the compact lines shown for one task."""
    validation = "unavailable" if result.validation_value is None else f"{result.validation_value:.3f}"
    holdout = "unavailable" if result.holdout_value is None else f"{result.holdout_value:.3f}"
    return (
        f"Reliability status: {result.status_label}.",
        f"Selected model: {result.selected_model or 'none'}. Baseline: {result.baseline}.",
        f"Primary validation metric: {validation}. Primary holdout metric: {holdout}.",
        f"Validation consistency: {consistency_text(result.validation)}",
        result.reason,
    )


def purchase_reliability(prediction: CustomerPurchasePrediction | None) -> ReliabilityResult:
    """Judge the purchase engine result already stored for this dataset."""
    if prediction is None:
        return insufficient_result("Customer purchase prediction", "Purchase predictions were not produced.")
    return assess_purchase(prediction)


def value_reliability(prediction: CustomerValuePrediction | None) -> ReliabilityResult:
    """Judge the future-sales engine result already stored for this dataset."""
    if prediction is None:
        return insufficient_result("Future customer sales", "Future-sales predictions were not produced.")
    return assess_future_sales(prediction)


def catalog_reliability(forecast: ProductDemandForecast | None) -> CatalogReliability | None:
    """Judge each product separately."""
    if forecast is None:
        return None
    return assess_product_catalog(forecast)
