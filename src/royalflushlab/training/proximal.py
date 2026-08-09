"""FedProx proximal penalty: a pure, independently testable function."""

from __future__ import annotations

import torch
from torch import nn


def proximal_penalty(model: nn.Module, reference: dict[str, torch.Tensor]) -> torch.Tensor:
    """Return ``sum(||theta - theta_reference||^2)`` over every named parameter."""
    total = torch.zeros((), dtype=torch.float32)
    for name, param in model.named_parameters():
        total = total + (param - reference[name]).pow(2).sum()
    return total
