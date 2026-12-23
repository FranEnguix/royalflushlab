"""Pure parameter-tensor operations shared by every consensus algorithm.

All operations act on ``state_dict``-shaped mappings of tensor name to
tensor, since every agent in a run shares one architecture and therefore
one common set of parameter-tensor keys.
"""

from __future__ import annotations

from collections.abc import Mapping

import torch
from torch import nn

StateDict = Mapping[str, torch.Tensor]


def convex_combine(
    state_i: StateDict, state_j: StateDict, weight_j: float
) -> dict[str, torch.Tensor]:
    """Return ``(1 - weight_j) * state_i + weight_j * state_j``, tensor by tensor."""
    return {key: (1.0 - weight_j) * state_i[key] + weight_j * state_j[key] for key in state_i}


def weighted_sum(
    self_weight: float,
    self_state: StateDict,
    neighbor_weights: Mapping[str, float],
    neighbor_states: Mapping[str, StateDict],
) -> dict[str, torch.Tensor]:
    """Return ``self_weight * self_state + sum_j neighbor_weights[j] * neighbor_states[j]``."""
    result = {key: self_weight * tensor for key, tensor in self_state.items()}
    for neighbor_id, weight in neighbor_weights.items():
        neighbor_state = neighbor_states[neighbor_id]
        for key in result:
            result[key] = result[key] + weight * neighbor_state[key]
    return result


def flatten_state_dict(state: StateDict) -> torch.Tensor:
    """Flatten and concatenate all tensors in a fixed, sorted key order."""
    return torch.cat([state[key].reshape(-1).float() for key in sorted(state)])


def flatten_parameters(model: nn.Module) -> torch.Tensor:
    """Flatten the trained weights alone, in a fixed, sorted name order.

    Buffers are left out: batch normalization keeps running statistics and a
    batch counter that reaches thousands, which would swamp any similarity
    between two models' weights.
    """
    parameters = dict(model.named_parameters())
    return torch.cat([parameters[name].detach().reshape(-1).float() for name in sorted(parameters)])


def clone_state_dict(state: StateDict) -> dict[str, torch.Tensor]:
    return {key: tensor.clone() for key, tensor in state.items()}
