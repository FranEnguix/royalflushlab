"""Shared validation helpers used by every schema module."""

from __future__ import annotations

from typing import Any

from royalflushlab.config.errors import ConfigValidationError


def require_mapping(value: Any, *, context: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ConfigValidationError(f"{context} must be a mapping, got {type(value).__name__}.")
    return value


def check_keys(
    mapping: dict[str, Any], *, allowed: set[str], required: set[str], context: str
) -> None:
    unknown = set(mapping) - allowed
    if unknown:
        raise ConfigValidationError(
            f"{context} has unknown field(s) {sorted(unknown)}; allowed fields are "
            f"{sorted(allowed)}."
        )
    missing = required - set(mapping)
    if missing:
        raise ConfigValidationError(f"{context} is missing required field(s) {sorted(missing)}.")


def require_str(value: Any, *, name: str, context: str) -> str:
    if not isinstance(value, str) or not value:
        raise ConfigValidationError(f"{context}.{name} must be a non-empty string.")
    return value


def require_positive_int(value: Any, *, name: str, context: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ConfigValidationError(f"{context}.{name} must be a positive integer.")
    return value


def require_positive_number(value: Any, *, name: str, context: str) -> float:
    if not isinstance(value, int | float) or isinstance(value, bool) or value <= 0:
        raise ConfigValidationError(f"{context}.{name} must be a positive number.")
    return float(value)


def require_non_negative_number(value: Any, *, name: str, context: str) -> float:
    if not isinstance(value, int | float) or isinstance(value, bool) or value < 0:
        raise ConfigValidationError(f"{context}.{name} must be a non-negative number.")
    return float(value)


def require_unit_interval(
    value: Any,
    *,
    name: str,
    context: str,
    low_exclusive: bool = False,
    high_exclusive: bool = False,
) -> float:
    if not isinstance(value, int | float) or isinstance(value, bool):
        raise ConfigValidationError(f"{context}.{name} must be a number in [0, 1].")
    low_ok = value > 0 if low_exclusive else value >= 0
    high_ok = value < 1 if high_exclusive else value <= 1
    if not (low_ok and high_ok):
        raise ConfigValidationError(f"{context}.{name} must be in the range [0, 1].")
    return float(value)


def require_choice(value: Any, *, name: str, context: str, choices: set[str]) -> str:
    if value not in choices:
        raise ConfigValidationError(f"{context}.{name} must be one of {sorted(choices)}.")
    return str(value)
