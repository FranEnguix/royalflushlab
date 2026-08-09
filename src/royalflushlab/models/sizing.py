"""Model payload sizing: raw trainable-parameter byte count."""

from __future__ import annotations

from torch import nn


def model_size_bytes(model: nn.Module) -> int:
    """Sum of all trainable parameter tensor sizes in bytes.

    ``sum(parameter.numel() * parameter.element_size())``, per the design
    doc's ``model_sizes.csv`` definition. Counts application-level payload
    only; no protocol/serialization overhead is simulated.
    """
    return sum(p.numel() * p.element_size() for p in model.parameters())
