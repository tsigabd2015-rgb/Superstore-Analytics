"""Validate a canonical retail table before analysis.

The input is one row per order line or transaction. This module checks the
columns that are present and returns a copy. It does not read files, drop
rows, or fill in missing business values.
"""

from __future__ import annotations

import logging

import pandas as pd

from src.data.schema import FieldType, field_metadata

LOGGER = logging.getLogger("superstore.analytics")

_FIELDS = {field.name: field for field in field_metadata()}


class AnalyticsDataError(ValueError):
    """Raised when a table cannot be analysed under the retail rules."""

    def __init__(self, message: str, *, code: str) -> None:
        super().__init__(message)
        self.code = code


def validate_analytics_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Copy a canonical table after checking the columns that are present.

    ``order_date`` and ``ship_date`` must already be datetimes. Numeric
    measures must already be numeric. The upload workflow is responsible for
    parsing dates and numbers. Rows are not removed.

    Args:
        frame: A table using canonical field names.

    Returns:
        A copy of ``frame``. The caller's object is not modified.

    Raises:
        AnalyticsDataError: ``frame`` is not a dataframe or a present canonical
            column has the wrong type.
    """
    if not isinstance(frame, pd.DataFrame):
        raise AnalyticsDataError(
            "Analytics expects a table of canonical retail fields.",
            code="invalid_input",
        )
    checked = frame.copy()
    for name in checked.columns:
        spec = _FIELDS.get(str(name))
        if spec is None:
            continue
        series = checked[name]
        if spec.data_type is FieldType.DATE and not pd.api.types.is_datetime64_any_dtype(series):
            raise AnalyticsDataError(
                f"{name} must be a datetime column before analysis.",
                code="invalid_type",
            )
        if spec.data_type is FieldType.DECIMAL and not _is_measure(series):
            raise AnalyticsDataError(
                f"{name} must be numeric before analysis.",
                code="invalid_type",
            )
    LOGGER.debug("Validated %s canonical rows for analysis.", len(checked))
    return checked


def _is_measure(series: pd.Series) -> bool:
    if pd.api.types.is_bool_dtype(series):
        return False
    return pd.api.types.is_numeric_dtype(series)
