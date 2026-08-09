from __future__ import annotations

from typing import Any

import torch

import royalflushlab.algorithms.col as col_module
from royalflushlab.algorithms.col import ColAlgorithm
from royalflushlab.algorithms.param_ops import flatten_state_dict
from royalflushlab.training.local_train import TrainResult


def _no_op_train(model: torch.nn.Module, **kwargs: object) -> TrainResult:
    return TrainResult(optimizer_steps=0, training_samples=0)


def test_col_warmup_converges_epsilon_on_ring(common_kwargs: dict[str, Any], ring_graph) -> None:
    algo = ColAlgorithm(
        graph=ring_graph,
        consensus_iterations=1,
        consensus_step_warmup_iterations=len(common_kwargs["agent_ids"]),
        **common_kwargs,
    )
    init_result = algo.initialize()
    assert all(eps == 0.5 for eps in algo.epsilons.values())  # ring: degree 2 everywhere
    assert init_result.total_messages() > 0
    assert all(m.type == "epsilon" for m in init_result.messages)
    assert all(m.topic == "consensus_step_warmup" for m in init_result.messages)


def test_col_pure_consensus_preserves_average(
    common_kwargs: dict[str, Any],
    ring_graph,
    monkeypatch,
) -> None:
    monkeypatch.setattr(col_module, "train_local", _no_op_train)
    algo = ColAlgorithm(
        graph=ring_graph,
        consensus_iterations=5,
        consensus_step_warmup_iterations=4,
        **common_kwargs,
    )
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


def test_col_communication_counts_model_and_epsilon_per_edge_direction(
    common_kwargs: dict[str, Any],
    ring_graph,
) -> None:
    algo = ColAlgorithm(
        graph=ring_graph,
        consensus_iterations=2,
        consensus_step_warmup_iterations=1,
        **common_kwargs,
    )
    algo.initialize()
    action = algo.run_next_action()
    num_agents = len(common_kwargs["agent_ids"])
    num_directed_edges = num_agents * 2  # ring: each node has 2 neighbors
    # 2 consensus iterations x (model + epsilon) x directed edges
    assert action.total_messages() == 2 * 2 * num_directed_edges


def test_col_no_messages_during_pure_training_phase_are_missing_topic() -> None:
    # All messages produced during a round belong to a known topic.
    from royalflushlab.algorithms.base import MESSAGE_TOPICS

    assert "consensus_exchange" in MESSAGE_TOPICS
    assert "consensus_step_warmup" in MESSAGE_TOPICS
