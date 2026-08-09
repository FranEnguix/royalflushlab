from __future__ import annotations

from typing import Any

import torch

import royalflushlab.algorithms.acol as acol_module
from royalflushlab.algorithms.acol import AcolAlgorithm
from royalflushlab.algorithms.param_ops import flatten_state_dict
from royalflushlab.training.local_train import TrainResult


def _no_op_train(model: torch.nn.Module, **kwargs: object) -> TrainResult:
    return TrainResult(optimizer_steps=0, training_samples=0)


def _make(common_kwargs: dict[str, Any], ring_graph, **overrides: object) -> AcolAlgorithm:
    kwargs = dict(common_kwargs)
    kwargs.update(overrides)
    return AcolAlgorithm(
        graph=ring_graph, consensus_iterations=3, consensus_step_warmup_iterations=2, **kwargs
    )


def test_acol_warmup_uses_pairwise_epsilon_min(common_kwargs: dict[str, Any], ring_graph) -> None:
    algo = _make(common_kwargs, ring_graph)
    algo.initialize()
    # Ring: all agents have degree 2, so every initial epsilon is already 0.5;
    # pairwise min-exchange must leave every epsilon at 0.5.
    assert all(eps == 0.5 for eps in algo.epsilons.values())


def test_acol_pairwise_consensus_preserves_pair_sum(
    common_kwargs: dict[str, Any],
    ring_graph,
    monkeypatch,
) -> None:
    monkeypatch.setattr(acol_module, "train_local", _no_op_train)
    algo = _make(common_kwargs, ring_graph)
    algo.initialize()

    agent_ids = common_kwargs["agent_ids"]
    total_before = torch.stack(
        [flatten_state_dict(algo.models[a].state_dict()) for a in agent_ids]
    ).sum(dim=0)

    # Force every agent through training (no-op) then run many pairwise interactions.
    for agent_id in agent_ids:
        algo._do_training(agent_id)
    for _ in range(50):
        algo._do_consensus_interaction(algo._scheduler.next_agent(agent_ids))

    total_after = torch.stack(
        [flatten_state_dict(algo.models[a].state_dict()) for a in agent_ids]
    ).sum(dim=0)
    assert torch.allclose(total_before, total_after, atol=1e-4)


def test_acol_deterministic_activation_order_replay(
    common_kwargs: dict[str, Any],
    ring_graph,
) -> None:
    algo_1 = _make(common_kwargs, ring_graph)
    algo_2 = _make(common_kwargs, ring_graph)
    order_1 = [algo_1._scheduler.next_agent(common_kwargs["agent_ids"]) for _ in range(30)]
    order_2 = [algo_2._scheduler.next_agent(common_kwargs["agent_ids"]) for _ in range(30)]
    assert order_1 == order_2


def test_acol_local_round_completes_after_h_interactions(
    common_kwargs: dict[str, Any],
    ring_graph,
) -> None:
    algo = _make(common_kwargs, ring_graph)
    algo.initialize()
    agent_id = common_kwargs["agent_ids"][0]
    algo._do_training(agent_id)
    for h in range(1, algo.consensus_iterations + 1):
        action = algo._do_consensus_interaction(agent_id)
        if h < algo.consensus_iterations:
            assert action.completed_local_round_agent is None
        else:
            assert action.completed_local_round_agent == agent_id
            assert set(action.evaluation_agent_ids) == set(common_kwargs["agent_ids"])
    assert algo.round_tracker.local_round(agent_id) == 1


def test_acol_communication_includes_model_and_epsilon_both_directions(
    common_kwargs: dict[str, Any],
    ring_graph,
) -> None:
    algo = _make(common_kwargs, ring_graph)
    algo.initialize()
    agent_id = common_kwargs["agent_ids"][0]
    algo._do_training(agent_id)
    action = algo._do_consensus_interaction(agent_id)
    assert len(action.messages) == 4  # model x2 + epsilon x2
    types = {m.type for m in action.messages}
    assert types == {algo.model_type, "epsilon"}
