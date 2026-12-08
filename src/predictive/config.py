"""Training budgets for the predictive engines.

The standard budget evaluates every installed candidate with the existing
two-configuration search. A resource-constrained budget is explicit: skipped
candidates stay in the comparison and are not treated as failed models.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PredictiveBudget:
    """Limits for one predictive run. Defaults match the current methodology."""

    max_candidates: int | None = None
    max_hyperparameter_configurations: int = 2
    max_fit_seconds: float | None = None
    max_products: int | None = None
    cpu_threads: int = 1
    random_seed: int = 0
    advanced_models: bool = True
    mode: str = "standard"


def standard_budget() -> PredictiveBudget:
    """Return the budget that preserves the current candidate list and search."""
    return PredictiveBudget()


def resource_constrained_budget() -> PredictiveBudget:
    """Return a smaller CPU budget. Advanced models are skipped, not failed."""
    return PredictiveBudget(
        max_candidates=None,
        max_hyperparameter_configurations=1,
        max_fit_seconds=120.0,
        max_products=250,
        cpu_threads=1,
        random_seed=0,
        advanced_models=False,
        mode="resource_constrained",
    )


def budget_for_mode(mode: str) -> PredictiveBudget:
    """Return the standard or resource-constrained budget."""
    if mode == "resource_constrained":
        return resource_constrained_budget()
    if mode != "standard":
        raise ValueError("The training budget mode must be standard or resource_constrained.")
    return standard_budget()
