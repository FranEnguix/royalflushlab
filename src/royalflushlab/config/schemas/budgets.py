"""Budgets schema: the four comparison-budget targets.

The training budget is given either as ``training_examples`` or as
``training_passes`` over the run's training data. Only passes let algorithms
that finish whole rounds stop exactly on the budget, because the number of
training examples per round depends on the dataset and partition.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

from royalflushlab.config.errors import ConfigValidationError
from royalflushlab.config.schemas._util import (
    check_keys,
    require_mapping,
    require_positive_int,
    require_positive_number,
)

_REQUIRED = {"algorithm_time_seconds", "communication_bytes", "message_count"}
_TRAINING = {"training_examples", "training_passes"}
_ALLOWED = _REQUIRED | _TRAINING


@dataclass(frozen=True)
class BudgetsConfig:
    training_examples: int | None
    """``None`` until :meth:`resolve` when the budget is given in passes."""
    algorithm_time_seconds: float
    communication_bytes: int
    message_count: int
    training_passes: int | None = None

    def resolve(self, *, training_pool_size: int) -> BudgetsConfig:
        """The same budgets with ``training_examples`` known for one run."""
        if self.training_passes is None:
            return self
        return replace(self, training_examples=self.training_passes * training_pool_size)

    def to_dict(self) -> dict[str, Any]:
        return {
            **(
                {"training_examples": self.training_examples}
                if self.training_passes is None
                else {"training_passes": self.training_passes}
            ),
            "algorithm_time_seconds": self.algorithm_time_seconds,
            "communication_bytes": self.communication_bytes,
            "message_count": self.message_count,
        }

    @classmethod
    def from_dict(cls, raw: Any, *, context: str = "budgets") -> BudgetsConfig:
        mapping = require_mapping(raw, context=context)
        check_keys(mapping, allowed=_ALLOWED, required=_REQUIRED, context=context)
        if len(_TRAINING & set(mapping)) != 1:
            raise ConfigValidationError(f"{context} needs exactly one of {sorted(_TRAINING)}.")
        training_examples: int | None = None
        training_passes: int | None = None
        if "training_passes" in mapping:
            training_passes = require_positive_int(
                mapping["training_passes"], name="training_passes", context=context
            )
        else:
            training_examples = int(
                require_positive_number(
                    mapping["training_examples"], name="training_examples", context=context
                )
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
            training_examples=training_examples,
            algorithm_time_seconds=algorithm_time_seconds,
            communication_bytes=int(communication_bytes),
            message_count=int(message_count),
            training_passes=training_passes,
        )
