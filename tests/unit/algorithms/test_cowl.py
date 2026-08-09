from __future__ import annotations

from typing import Any

import torch

import royalflushlab.algorithms.cowl as cowl_module
from royalflushlab.algorithms.cowl import CowlAlgorithm
from royalflushlab.algorithms.param_ops import flatten_state_dict
from royalflushlab.training.local_train import TrainResult


def _no_op_train(model: torch.nn.Module, **kwargs: object) -> TrainResult:
    return TrainResult(optimizer_steps=0, training_samples=0)


def test_cowl_has_no_epsilon_state(common_kwargs: dict[str, Any], ring_graph) -> None:
    algo = CowlAlgorithm(graph=ring_graph, consensus_iterations=1, **common_kwargs)
    assert not hasattr(algo, "epsilons")


def test_cowl_initialize_only_exchanges_degree(common_kwargs: dict[str, Any], ring_graph) -> None:
    algo = CowlAlgorithm(graph=ring_graph, consensus_iterations=1, **common_kwargs)
    init_result = algo.initialize()
    assert all(m.type == "degree" for m in init_result.messages)
    assert all(m.topic == "degree_initial_exchange" for m in init_result.messages)


def test_cowl_weights_nonnegative_diagonal_and_row_sums(
    common_kwargs: dict[str, Any],
    ring_graph,
) -> None:
    algo = CowlAlgorithm(graph=ring_graph, consensus_iterations=1, **common_kwargs)
    for agent_id, row in algo.weights.items():
        assert row[agent_id] >= 0.0
        assert sum(row.values()) == 1.0


def test_cowl_pure_consensus_preserves_average(
    common_kwargs: dict[str, Any],
    ring_graph,
    monkeypatch,
) -> None:
    monkeypatch.setattr(cowl_module, "train_local", _no_op_train)
    algo = CowlAlgorithm(graph=ring_graph, consensus_iterations=5, **common_kwargs)
    algo.initialize()

    agent_ids = common_kwargs["agent_ids"]
    average_before = torch.stack(
        [flatten_state_dict(algo.models[a].state_dict()) for a in agent_ids]
    ).mean(dim=0)

    algo.run_next_action()

    average_after = torch.stack(
        [flatten_state_dict(algo.models[a].state_dict()) for a in agent_ids]
    ).mean(dim=0)
    assert torch.allclose(average_before, average_after, atol=1e-4)


def test_cowl_consensus_exchange_carries_no_epsilon_payload(
    common_kwargs: dict[str, Any],
    ring_graph,
) -> None:
    algo = CowlAlgorithm(graph=ring_graph, consensus_iterations=2, **common_kwargs)
    algo.initialize()
    action = algo.run_next_action()
    assert not any(m.type == "epsilon" for m in action.messages)
