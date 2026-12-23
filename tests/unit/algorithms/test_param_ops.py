from __future__ import annotations

import torch
from torch import nn

from royalflushlab.algorithms.param_ops import (
    clone_state_dict,
    convex_combine,
    flatten_parameters,
    flatten_state_dict,
    weighted_sum,
)


def test_convex_combine_matches_hand_computation() -> None:
    state_i = {"w": torch.tensor([1.0, 2.0])}
    state_j = {"w": torch.tensor([3.0, 4.0])}
    result = convex_combine(state_i, state_j, weight_j=0.25)
    expected = 0.75 * torch.tensor([1.0, 2.0]) + 0.25 * torch.tensor([3.0, 4.0])
    assert torch.allclose(result["w"], expected)


def test_convex_combine_pairwise_sum_preservation() -> None:
    state_i = {"w": torch.tensor([2.0, -1.0])}
    state_j = {"w": torch.tensor([-2.0, 5.0])}
    new_i = convex_combine(state_i, state_j, weight_j=0.3)
    new_j = convex_combine(state_j, state_i, weight_j=0.3)
    sum_before = state_i["w"] + state_j["w"]
    sum_after = new_i["w"] + new_j["w"]
    assert torch.allclose(sum_before, sum_after)


def test_weighted_sum_matches_hand_computation() -> None:
    self_state = {"w": torch.tensor([1.0])}
    neighbor_states = {"a2": {"w": torch.tensor([2.0])}, "a3": {"w": torch.tensor([3.0])}}
    result = weighted_sum(0.5, self_state, {"a2": 0.2, "a3": 0.3}, neighbor_states)
    expected = 0.5 * 1.0 + 0.2 * 2.0 + 0.3 * 3.0
    assert torch.allclose(result["w"], torch.tensor([expected]))


def test_weighted_sum_all_neighbor_average_preservation() -> None:
    # Doubly-stochastic-style weights (all agents equal weight 1/3) preserve the average.
    states = {
        "a1": {"w": torch.tensor([1.0, 0.0])},
        "a2": {"w": torch.tensor([0.0, 2.0])},
        "a3": {"w": torch.tensor([4.0, 4.0])},
    }
    average_before = sum((s["w"] for s in states.values()), torch.zeros(2)) / 3
    updated = {}
    for agent_id in states:
        others = {n: 1 / 3 for n in states if n != agent_id}
        updated[agent_id] = weighted_sum(1 / 3, states[agent_id], others, states)
    average_after = sum((s["w"] for s in updated.values()), torch.zeros(2)) / 3
    assert torch.allclose(average_before, average_after, atol=1e-6)


def test_flatten_state_dict_is_order_independent_of_dict_insertion() -> None:
    state_a = {"b": torch.tensor([2.0]), "a": torch.tensor([1.0])}
    state_b = {"a": torch.tensor([1.0]), "b": torch.tensor([2.0])}
    assert torch.equal(flatten_state_dict(state_a), flatten_state_dict(state_b))


def test_clone_state_dict_is_independent_copy() -> None:
    state = {"w": torch.tensor([1.0, 2.0])}
    cloned = clone_state_dict(state)
    cloned["w"] += 1
    assert torch.equal(state["w"], torch.tensor([1.0, 2.0]))


def test_flatten_parameters_ignores_batch_normalization_counters() -> None:
    model = nn.Sequential(nn.Linear(2, 3), nn.BatchNorm1d(3))
    before = flatten_parameters(model)
    model.get_buffer("1.num_batches_tracked").fill_(5000)
    model.get_buffer("1.running_mean").fill_(7.0)

    assert torch.equal(flatten_parameters(model), before)
    assert before.numel() == sum(p.numel() for p in model.parameters())


def test_flatten_parameters_matches_the_state_without_buffers() -> None:
    model = nn.Sequential(nn.Linear(4, 3), nn.ReLU(), nn.Linear(3, 2))
    assert torch.equal(flatten_parameters(model), flatten_state_dict(model.state_dict()))
