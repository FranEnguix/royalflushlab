"""Training schema: shared local-training configuration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from royalflushlab.config.schemas._util import (
    check_keys,
    require_choice,
    require_mapping,
    require_non_negative_number,
    require_positive_int,
    require_positive_number,
)

_REQUIRED = {"local_epochs", "optimizer", "loss", "lr", "weight_decay", "batch_size"}
_ALLOWED = _REQUIRED | {"initial_weights"}
SHARED_INITIAL_WEIGHTS = "shared"
PER_AGENT_INITIAL_WEIGHTS = "per_agent"
_INITIAL_WEIGHTS = {SHARED_INITIAL_WEIGHTS, PER_AGENT_INITIAL_WEIGHTS}
_OPTIMIZERS = {"adam"}
_LOSSES = {"cross_entropy"}


@dataclass(frozen=True)
class TrainingConfig:
    local_epochs: int
    optimizer: str
    loss: str
    lr: float
    weight_decay: float
    batch_size: int
    initial_weights: str = SHARED_INITIAL_WEIGHTS

    def to_dict(self) -> dict[str, Any]:
        return {
            "local_epochs": self.local_epochs,
            "optimizer": self.optimizer,
            "loss": self.loss,
            "lr": self.lr,
            "weight_decay": self.weight_decay,
            "batch_size": self.batch_size,
            "initial_weights": self.initial_weights,
        }

    @classmethod
    def from_dict(cls, raw: Any, *, context: str = "training") -> TrainingConfig:
        mapping = require_mapping(raw, context=context)
        check_keys(mapping, allowed=_ALLOWED, required=_REQUIRED, context=context)
        return cls(
            local_epochs=require_positive_int(
                mapping["local_epochs"], name="local_epochs", context=context
            ),
            optimizer=require_choice(
                mapping["optimizer"], name="optimizer", context=context, choices=_OPTIMIZERS
            ),
            loss=require_choice(mapping["loss"], name="loss", context=context, choices=_LOSSES),
            lr=require_positive_number(mapping["lr"], name="lr", context=context),
            weight_decay=require_non_negative_number(
                mapping["weight_decay"], name="weight_decay", context=context
            ),
            batch_size=require_positive_int(
                mapping["batch_size"], name="batch_size", context=context
            ),
            initial_weights=require_choice(
                mapping.get("initial_weights", SHARED_INITIAL_WEIGHTS),
                name="initial_weights",
                context=context,
                choices=_INITIAL_WEIGHTS,
            ),
        )
