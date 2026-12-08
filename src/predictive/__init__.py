"""Predictive checks, preparation, evaluation, forecasts, and customer models.

The package accepts a canonical order-line table. It does not depend on the
dashboard.
"""

from src.predictive.capabilities import available_predictive_names, detect_predictive_capabilities
from src.predictive.customer_models import predict_customer_purchase, predict_future_customer_value
from src.predictive.evaluation import (
    chronological_split,
    evaluate_classification,
    evaluate_regression,
    evaluation_plan,
    naive_baseline,
    require_same_horizon,
    rolling_origin_windows,
    seasonal_naive_baseline,
)
from src.predictive.exceptions import PredictiveDataError
from src.predictive.forecasting import forecast_monthly_sales
from src.predictive.product_demand import forecast_product_demand
from src.predictive.preparation import (
    FORECAST_MIN_OBSERVED_PERIODS,
    FREQUENCIES,
    HOLDOUT_MIN_OBSERVED_PERIODS,
    prepare_product_demand,
    prepare_sales_series,
)
from src.predictive.validation import inspect_predictive_frame

__all__ = [
    "FORECAST_MIN_OBSERVED_PERIODS",
    "FREQUENCIES",
    "HOLDOUT_MIN_OBSERVED_PERIODS",
    "PredictiveDataError",
    "available_predictive_names",
    "chronological_split",
    "detect_predictive_capabilities",
    "evaluate_classification",
    "evaluate_regression",
    "evaluation_plan",
    "forecast_monthly_sales",
    "forecast_product_demand",
    "inspect_predictive_frame",
    "naive_baseline",
    "predict_customer_purchase",
    "predict_future_customer_value",
    "prepare_product_demand",
    "prepare_sales_series",
    "require_same_horizon",
    "rolling_origin_windows",
    "seasonal_naive_baseline",
]
