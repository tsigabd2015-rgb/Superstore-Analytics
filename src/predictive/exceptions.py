"""Errors raised by the predictive package.

These errors describe a table or an evaluation input that cannot be used.
They do not score a model and they do not change the caller's data.
"""

from __future__ import annotations


class PredictiveDataError(ValueError):
    """Raised when predictive preparation or evaluation cannot proceed."""

    def __init__(self, message: str, *, code: str) -> None:
        super().__init__(message)
        self.code = code
