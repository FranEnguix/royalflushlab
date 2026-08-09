"""Optimizer/loss factories.

Only ``adam`` and ``cross_entropy`` are implemented (design_decisions.md,
item 6): they are the only identifiers that appear anywhere in the
authoritative inputs. The dispatch is structured so a new identifier is a
one-line addition to each factory.
"""

from __future__ import annotations

import torch
from torch import nn

from royalflushlab.config.schemas.training import TrainingConfig


def build_optimizer(model: nn.Module, training: TrainingConfig) -> torch.optim.Optimizer:
    if training.optimizer == "adam":
        return torch.optim.Adam(
            model.parameters(), lr=training.lr, weight_decay=training.weight_decay
        )
    raise ValueError(
        f"Unknown optimizer '{training.optimizer}'."
    )  # pragma: no cover - schema-guarded


def build_loss(training: TrainingConfig) -> nn.Module:
    if training.loss == "cross_entropy":
        return nn.CrossEntropyLoss()
    raise ValueError(f"Unknown loss '{training.loss}'.")  # pragma: no cover - schema-guarded
