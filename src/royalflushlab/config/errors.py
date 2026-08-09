"""Shared validation error types for configuration parsing and expansion."""

from __future__ import annotations


class ConfigValidationError(ValueError):
    """Raised when a grid, workload, or concrete-experiment value is invalid.

    Carries a stable, human-readable message intended to be shown directly
    to the user (for example, in ``expand --skip-invalid`` skip reports).
    """


class CombinationValidationError(ConfigValidationError):
    """Raised when one resolved grid combination fails validation.

    Distinct from :class:`ConfigValidationError` so the expander can tell
    "the grid file itself is malformed" apart from "this particular resolved
    combination is invalid", which only the latter is eligible to be skipped
    by ``--skip-invalid``.
    """

    def __init__(self, message: str, *, combination_label: str) -> None:
        super().__init__(message)
        self.combination_label = combination_label
