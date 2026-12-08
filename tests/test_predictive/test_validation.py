"""Inspection counts problems and keeps every source row."""

from __future__ import annotations

import pandas as pd
import pytest

from src.predictive.exceptions import PredictiveDataError
from src.predictive.validation import inspect_predictive_frame


def test_inspection_keeps_negatives_zeros_missing_and_duplicates() -> None:
    frame = pd.DataFrame(
        {
            "order_id": ["A", "A", "A", "B"],
            "order_date": pd.to_datetime(["2026-01-01", "2026-01-02", "2026-01-01", None]),
            "sales": [-5.0, 0.0, -4.0, None],
            "profit": [-1.0, 2.0, -1.0, 3.0],
            "product_id": ["P1", "P1", "P1", "P2"],
            "product_name": ["Chair", "Stool", "Chair", "Lamp"],
        }
    )
    before = frame.copy()
    report = inspect_predictive_frame(frame)
    assert report.row_count == 4
    assert report.duplicate_row_count == 0
    assert report.negative_sales_count == 2
    assert report.zero_sales_count == 1
    assert report.missing_sales_count == 1
    assert report.negative_profit_count == 2
    assert report.undated_count == 1
    assert report.inconsistent_order_count == 1
    assert any(conflict.field == "product_id" and conflict.value == "P1" for conflict in report.identity_conflicts)
    assert any("negative sales" in message and "kept" in message for message in report.messages)
    assert any("Missing is not treated as zero" in message for message in report.messages)
    assert any("not merged" in message for message in report.messages)
    pd.testing.assert_frame_equal(frame, before)


def test_exact_duplicates_are_counted_and_kept() -> None:
    frame = pd.DataFrame(
        {
            "order_date": pd.to_datetime(["2026-01-01", "2026-01-01"]),
            "sales": [10.0, 10.0],
        }
    )
    report = inspect_predictive_frame(frame)
    assert report.duplicate_row_count == 1
    assert report.row_count == 2
    assert "kept" in " ".join(report.messages)


def test_invalid_dates_and_numbers_raise_without_changing_the_frame() -> None:
    dates = pd.DataFrame({"order_date": ["2026-01-01"], "sales": [1.0]})
    numbers = pd.DataFrame({"order_date": pd.to_datetime(["2026-01-01"]), "sales": ["abc"]})
    before = numbers.copy()
    with pytest.raises(PredictiveDataError) as date_error:
        inspect_predictive_frame(dates)
    with pytest.raises(PredictiveDataError) as number_error:
        inspect_predictive_frame(numbers)
    assert date_error.value.code == "invalid_type"
    assert number_error.value.code == "invalid_type"
    pd.testing.assert_frame_equal(numbers, before)


def test_empty_table_has_no_deletions() -> None:
    frame = pd.DataFrame({"order_date": pd.to_datetime([]), "sales": pd.Series([], dtype=float)})
    report = inspect_predictive_frame(frame)
    assert report.row_count == 0
    assert report.duplicate_row_count == 0
    assert report.negative_sales_count == 0
    assert report.messages[0].startswith("0 rows")


def test_non_finite_sales_are_reported() -> None:
    frame = pd.DataFrame(
        {"order_date": pd.to_datetime(["2026-01-01", "2026-01-02"]), "sales": [1.0, float("inf")]}
    )
    report = inspect_predictive_frame(frame)
    assert report.non_finite_sales_count == 1
    assert report.row_count == 2
