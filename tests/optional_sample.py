"""Markers and skip helpers for optional Sample Superstore files.

The public portfolio Path A uses the synthetic demo and does not ship the
teaching extract. Tests that read the local cleaned or raw Sample Superstore
files must declare that dependency explicitly.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from dashboard.canonical_loader import default_cleaned_path

CLEANED_SAMPLE_PATH = default_cleaned_path()
RAW_SAMPLE_PATH = Path(__file__).resolve().parents[1] / "data" / "raw" / "superstore.csv"

_MISSING_CLEANED = "Optional Sample Superstore cleaned table is not on this machine."
_MISSING_RAW = "Optional Sample Superstore raw CSV is not on this machine."

requires_cleaned_sample = pytest.mark.skipif(
    not CLEANED_SAMPLE_PATH.is_file(),
    reason=_MISSING_CLEANED,
)
requires_raw_sample = pytest.mark.skipif(
    not RAW_SAMPLE_PATH.is_file(),
    reason=_MISSING_RAW,
)

# Named marker for ``pytest -m "not optional_sample"`` deselection.
optional_sample = pytest.mark.optional_sample


def optional_cleaned_sample(test_fn):
    """Mark and skip when the cleaned Sample Superstore table is absent."""
    return optional_sample(requires_cleaned_sample(test_fn))


def optional_raw_sample(test_fn):
    """Mark and skip when the raw Sample Superstore CSV is absent."""
    return optional_sample(requires_raw_sample(test_fn))
