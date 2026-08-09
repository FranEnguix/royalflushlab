"""Schema-versioned evaluation and best-model policy defaults.

The grid has no logging/metric-selection/checkpoint-storage switches; the
expander materializes this fixed, versioned policy into every concrete
experiment YAML (design doc, "Configuration files" and checkpoint-policy
sections).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

CURRENT_EVALUATION_POLICY_VERSION = 1


@dataclass(frozen=True)
class EvaluationPolicy:
    schema_version: int
    best_model_split: str
    best_model_metric: str
    best_model_tie_break: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "best_model_split": self.best_model_split,
            "best_model_metric": self.best_model_metric,
            "best_model_tie_break": self.best_model_tie_break,
        }

    @classmethod
    def default(cls) -> EvaluationPolicy:
        return cls(
            schema_version=CURRENT_EVALUATION_POLICY_VERSION,
            best_model_split="validation",
            best_model_metric="f1_macro",
            best_model_tie_break="earlier",
        )
