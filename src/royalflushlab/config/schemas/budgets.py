"""Budgets schema: the four comparison-budget targets."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from royalflushlab.config.schemas._util import check_keys, require_mapping, require_positive_number

_ALLOWED = {
    "training_examples",
    "algorithm_time_seconds",
    "communication_bytes",
    "message_count",
}


@dataclass(frozen=True)
class BudgetsConfig:
    training_examples: int
    algorithm_time_seconds: float
    communication_bytes: int
    message_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "training_examples": self.training_examples,
            "algorithm_time_seconds": self.algorithm_time_seconds,
            "communication_bytes": self.communication_bytes,
            "message_count": self.message_count,
        }

    @classmethod
    def from_dict(cls, raw: Any, *, context: str = "budgets") -> BudgetsConfig:
        mapping = require_mapping(raw, context=context)
        check_keys(mapping, allowed=_ALLOWED, required=_ALLOWED, context=context)
        training_examples = require_positive_number(
            mapping["training_examples"], name="training_examples", context=context
        )
        communication_bytes = require_positive_number(
            mapping["communication_bytes"], name="communication_bytes", context=context
        )
        message_count = require_positive_number(
            mapping["message_count"], name="message_count", context=context
        )
        algorithm_time_seconds = require_positive_number(
            mapping["algorithm_time_seconds"], name="algorithm_time_seconds", context=context
        )
        return cls(
            training_examples=int(training_examples),
            algorithm_time_seconds=algorithm_time_seconds,
            communication_bytes=int(communication_bytes),
            message_count=int(message_count),
        )
