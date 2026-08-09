from __future__ import annotations

from typing import Any

import torch

import royalflushlab.algorithms.acowl as acowl_module
from royalflushlab.algorithms.acowl import AcowlAlgorithm
from royalflushlab.algorithms.param_ops import flatten_state_dict
from royalflushlab.training.local_train import TrainResult


def _no_op_train(model: torch.nn.Module, **kwargs: object) -> TrainResult:
    return TrainResult(optimizer_steps=0, training_samples=0)


def test_acowl_has_no_epsilon_state(common_kwargs: dict[str, Any], ring_graph) -> None:
    algo = AcowlAlgorithm(graph=ring_graph, consensus_iterations=3, **common_kwargs)
    assert not hasattr(algo, "epsilons")


def test_acowl_initialize_exchanges_degree_only(common_kwargs: dict[str, Any], ring_graph) -> None:
    algo = AcowlAlgorithm(graph=ring_graph, consensus_iterations=3, **common_kwargs)
    init_result = algo.initialize()
    assert all(m.type == "degree" for m in init_result.messages)


def test_acowl_pairwise_consensus_preserves_pair_sum(
    common_kwargs: dict[str, Any],
    ring_graph,
    monkeypatch,
) -> None:
    monkeypatch.setattr(acowl_module, "train_local", _no_op_train)
    algo = AcowlAlgorithm(graph=ring_graph, consensus_iterations=3, **common_kwargs)
    algo.initialize()

    agent_ids = common_kwargs["agent_ids"]
    for agent_id in agent_ids:
        algo._do_training(agent_id)

    total_before = torch.stack(
        [flatten_state_dict(algo.models[a].state_dict()) for a in agent_ids]
    ).sum(dim=0)

    for _ in range(50):
        algo._do_consensus_interaction(algo._scheduler.next_agent(agent_ids))

    total_after = torch.stack(
        [flatten_state_dict(algo.models[a].state_dict()) for a in agent_ids]
    ).sum(dim=0)
    assert torch.allclose(total_before, total_after, atol=1e-4)


def test_acowl_consensus_exchange_carries_no_epsilon_or_degree_payload(
    common_kwargs: dict[str, Any],
    ring_graph,
) -> None:
    algo = AcowlAlgorithm(graph=ring_graph, consensus_iterations=3, **common_kwargs)
    algo.initialize()
    agent_id = common_kwargs["agent_ids"][0]
    algo._do_training(agent_id)
    action = algo._do_consensus_interaction(agent_id)
    assert all(m.type == algo.model_type for m in action.messages)
    assert len(action.messages) == 2
