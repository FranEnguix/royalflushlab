from __future__ import annotations

from typing import Any

import pytest
import torch
from torch import nn

from royalflushlab.algorithms.fedprox import FedProxAlgorithm
from royalflushlab.training.proximal import proximal_penalty


def test_proximal_penalty_matches_hand_computation() -> None:
    model = nn.Linear(2, 2, bias=False)
    with torch.no_grad():
        model.weight.copy_(torch.tensor([[1.0, 2.0], [3.0, 4.0]]))
    reference = {"weight": torch.zeros(2, 2)}
    penalty = proximal_penalty(model, reference)
    assert penalty.item() == pytest.approx(1.0 + 4.0 + 9.0 + 16.0)


def test_proximal_penalty_zero_at_reference() -> None:
    model = nn.Linear(2, 2, bias=False)
    reference = {"weight": model.weight.detach().clone()}
    assert proximal_penalty(model, reference).item() == pytest.approx(0.0)


def test_proximal_penalty_grows_with_distance() -> None:
    model = nn.Linear(2, 2, bias=False)
    reference = {"weight": torch.zeros(2, 2)}
    with torch.no_grad():
        model.weight.copy_(torch.full((2, 2), 1.0))
    near = proximal_penalty(model, reference).item()
    with torch.no_grad():
        model.weight.copy_(torch.full((2, 2), 5.0))
    far = proximal_penalty(model, reference).item()
    assert far > near


def test_fedprox_runs_end_to_end_and_produces_finite_parameters(
    common_kwargs: dict[str, Any],
) -> None:
    algo = FedProxAlgorithm(mu=0.1, **common_kwargs)
    action = algo.run_next_action()
    assert action.completed_global_round == 1
    for model in algo.agent_models_.values():
        for param in model.parameters():
            assert torch.isfinite(param).all()
