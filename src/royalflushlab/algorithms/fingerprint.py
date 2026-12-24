"""Label-free summaries of an agent's data, and the distance between two of them.

The encoder is the untrained shared starting model without its last linear
layer. Every agent already holds it, so it needs no training and no messages.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

BYTES_PER_VALUE = 4
ENCODING_BATCH_SIZE = 1024


@dataclass(frozen=True)
class Fingerprint:
    mean: torch.Tensor
    variance: float
    """Sum over the embedding dimensions of the variance between examples."""
    num_samples: int

    @property
    def num_bytes(self) -> int:
        return (self.mean.numel() + 2) * BYTES_PER_VALUE


@torch.no_grad()
def compute_fingerprint(
    model: nn.Module, features: torch.Tensor, *, device: torch.device
) -> Fingerprint:
    """Summarize the inputs of ``model``'s last linear layer over ``features``."""
    linear_layers = [module for module in model.modules() if isinstance(module, nn.Linear)]
    if not linear_layers:
        raise ValueError("A fingerprint needs a model with at least one linear layer.")
    if len(features) < 2:
        raise ValueError("A fingerprint needs at least two examples to estimate its noise.")
    embeddings: list[torch.Tensor] = []

    def keep_input(_module: nn.Module, inputs: tuple[Any, ...]) -> None:
        # Double precision, on the CPU because MPS does not support it.
        embeddings.append(inputs[0].flatten(1).cpu().double())

    was_training = model.training
    model.to(device)
    model.eval()
    hook = linear_layers[-1].register_forward_pre_hook(keep_input)
    try:
        for batch in features.split(ENCODING_BATCH_SIZE):
            model(batch.to(device))
    finally:
        hook.remove()
        model.train(was_training)
    embedded = torch.cat(embeddings)
    return Fingerprint(
        mean=embedded.mean(dim=0),
        variance=float(embedded.var(dim=0).sum()),
        num_samples=len(embedded),
    )


def fingerprint_distance(first: Fingerprint, second: Fingerprint) -> float:
    """Squared distance between the means beyond what sampling noise explains,
    relative to the spread of the examples. Zero when the data look alike."""
    spread = (first.variance + second.variance) / 2
    if spread == 0:
        return 0.0 if torch.equal(first.mean, second.mean) else float("inf")
    noise = first.variance / first.num_samples + second.variance / second.num_samples
    squared_distance = float(((first.mean - second.mean) ** 2).sum())
    return max(0.0, squared_distance - noise) / spread
