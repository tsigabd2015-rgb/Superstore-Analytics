"""Timed checks for the predictive engines on synthetic retail tables.

Run one size at a time from the project root:

    .\\.venv\\Scripts\\python.exe benchmarks/predictive_performance.py --size small

Sizes are small (10,000 rows), medium (100,000), large (500,000), and stress
(1,000,000). Nothing here runs during pytest. Model fits in this command use
the resource-constrained budget unless ``--full`` is passed. ``--full`` keeps
the standard candidate list and is intended for the small table.

The script prints one JSON object per stage. It does not write a results file.
Peak working-set memory is read from the process when Windows provides it.
tracemalloc covers Python allocations only and does not include booster memory.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
import tracemalloc
from typing import Callable

import numpy as np
import pandas as pd

from src.predictive.config import PredictiveBudget, resource_constrained_budget, standard_budget
from src.predictive.customer_snapshots import build_customer_snapshots
from src.predictive.forecasting import forecast_monthly_sales
from src.predictive.product_demand import forecast_product_demand

SIZES = {
    "small": 10_000,
    "medium": 100_000,
    "large": 500_000,
    "stress": 1_000_000,
}


def synthetic_orders(rows: int, seed: int = 0) -> pd.DataFrame:
    """Build one retail line table. The row count is exact."""
    rng = np.random.default_rng(seed)
    customers = max(20, rows // 40)
    products = max(10, rows // 200)
    months = 36 if rows >= 100_000 else 24
    customer_ids = np.array([f"C{index:05d}" for index in range(customers)])
    product_ids = np.array([f"P{index:04d}" for index in range(products)])
    product_names = np.array([f"Item {index}" for index in range(products)])
    chosen_customers = rng.integers(0, customers, size=rows)
    chosen_products = rng.integers(0, products, size=rows)
    month_index = rng.integers(0, months, size=rows)
    day = rng.integers(1, 28, size=rows)
    year = 2022 + month_index // 12
    month = month_index % 12 + 1
    order_dates = pd.to_datetime({"year": year, "month": month, "day": day})
    missing = rng.random(rows) < 0.02
    customer_values = customer_ids[chosen_customers].astype(object)
    customer_values[missing] = None
    conflict = rng.random(rows) < 0.01
    names = np.array([f"Item {index}" for index in chosen_products], dtype=object)
    names[conflict] = [f"{name} alias" for name in names[conflict]]
    frame = pd.DataFrame(
        {
            "order_id": [f"O{index // 2}" for index in range(rows)],
            "order_date": pd.to_datetime(order_dates),
            "customer_id": customer_values,
            "product_id": product_ids[chosen_products],
            "product_name": names,
            "quantity": rng.integers(1, 5, size=rows).astype(float),
            "sales": rng.normal(40.0, 15.0, size=rows),
        }
    )
    return frame


def _working_set_mb() -> float | None:
    if sys.platform != "win32":
        return None
    try:
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = Counters()
        counters.cb = ctypes.sizeof(counters)
        handle = ctypes.windll.kernel32.GetCurrentProcess()
        kernel = ctypes.windll.kernel32
        kernel.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
        kernel.K32GetProcessMemoryInfo.restype = wintypes.BOOL
        ok = kernel.K32GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb)
        if not ok or counters.PeakWorkingSetSize <= 0:
            return None
        return counters.PeakWorkingSetSize / (1024 * 1024)
    except Exception:
        return None


def _time(name: str, func: Callable[[], object]) -> dict[str, object]:
    tracemalloc.start()
    started = time.perf_counter()
    value = func()
    elapsed = time.perf_counter() - started
    _current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return {
        "stage": name,
        "seconds": round(elapsed, 3),
        "tracemalloc_peak_mb": round(peak / (1024 * 1024), 2),
        "process_peak_working_set_mb": None if _working_set_mb() is None else round(_working_set_mb() or 0, 2),
        "result": value,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark predictive preparation and fitting.")
    parser.add_argument("--size", choices=tuple(SIZES), default="small")
    parser.add_argument("--full", action="store_true", help="Use the standard training budget.")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    rows = SIZES[args.size]
    budget = standard_budget() if args.full else resource_constrained_budget()
    print(
        json.dumps(
            {
                "stage": "machine",
                "python": platform.python_version(),
                "platform": platform.platform(),
                "processor": platform.processor(),
                "cpu_count": __import__("os").cpu_count(),
                "rows": rows,
                "budget_mode": budget.mode,
                "note": (
                    "Process peak working set is cumulative for this process. "
                    "tracemalloc does not include native booster memory. "
                    "Resource-constrained mode skips advanced models."
                ),
            }
        )
    )
    frame = synthetic_orders(rows, seed=args.seed)
    prepared = _time("data_preparation", lambda: (len(frame), int(frame["customer_id"].isna().sum())))
    print(json.dumps({key: value for key, value in prepared.items() if key != "result"} | {"rows": prepared["result"][0], "missing_customer_ids": prepared["result"][1]}))
    snapshots = _time(
        "customer_snapshots",
        lambda: build_customer_snapshots(frame, observation_days=180, horizon_days=90),
    )
    print(
        json.dumps(
            {key: value for key, value in snapshots.items() if key != "result"}
            | {"labelled_snapshots": snapshots["result"].quality.labelled_snapshot_count}
        )
    )
    sales = _time(
        "monthly_sales",
        lambda: forecast_monthly_sales(frame, horizon=1, min_train=12, budget=budget),
    )
    print(
        json.dumps(
            {key: value for key, value in sales.items() if key != "result"}
            | {"selected_model": sales["result"].selected_model, "status": sales["result"].status}
        )
    )
    demand = _time(
        "product_demand",
        lambda: forecast_product_demand(frame, horizon=1, min_train=12, budget=budget),
    )
    print(
        json.dumps(
            {key: value for key, value in demand.items() if key != "result"}
            | {
                "identified_eligibility_rows": len(demand["result"].eligibility),
                "forecast_product_count": demand["result"].forecast_product_count,
                "identity_conflicts": len(demand["result"].identity_conflicts),
            }
        )
    )
    purchase_frame = frame.iloc[: min(len(frame), 2000)].copy()
    from src.predictive.customer_models import predict_customer_purchase, predict_future_customer_value

    shared = snapshots["result"] if len(frame) <= 2000 else build_customer_snapshots(
        purchase_frame, observation_days=180, horizon_days=90
    )
    purchase = _time(
        "customer_purchase",
        lambda: predict_customer_purchase(purchase_frame, snapshot_build=shared, budget=budget),
    )
    print(
        json.dumps(
            {key: value for key, value in purchase.items() if key != "result"}
            | {"selected_model": purchase["result"].selected_model, "status": purchase["result"].status, "rows_used": len(purchase_frame)}
        )
    )
    value = _time(
        "future_customer_sales",
        lambda: predict_future_customer_value(purchase_frame, snapshot_build=shared, budget=budget),
    )
    print(
        json.dumps(
            {key: value for key, value in value.items() if key != "result"}
            | {"selected_model": value["result"].selected_model, "status": value["result"].status, "rows_used": len(purchase_frame)}
        )
    )


if __name__ == "__main__":
    main()
