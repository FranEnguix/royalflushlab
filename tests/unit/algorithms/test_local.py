from __future__ import annotations

from typing import Any

from royalflushlab.algorithms.local import LocalAlgorithm


def test_local_agents_never_communicate(local_kwargs: dict[str, Any]) -> None:
    algo = LocalAlgorithm(**local_kwargs)
    init_result = algo.initialize()
    assert init_result.messages == ()
    action = algo.run_next_action()
    assert action.messages == ()
    assert action.total_bytes() == 0


def test_local_round_trains_every_agent_once(local_kwargs: dict[str, Any]) -> None:
    algo = LocalAlgorithm(**local_kwargs)
    algo.initialize()
    action = algo.run_next_action()
    assert action.completed_global_round == 1
    assert set(action.evaluation_agent_ids) == set(local_kwargs["agent_ids"])
    assert action.training_steps > 0


def test_local_agent_models_are_independent(local_kwargs: dict[str, Any]) -> None:
    algo = LocalAlgorithm(**local_kwargs)
    models = algo.agent_models()
    assert set(models) == set(local_kwargs["agent_ids"])
    params = {agent_id: [p.clone() for p in m.parameters()] for agent_id, m in models.items()}
    agent_ids = list(models)
    # Different agents get independently initialized models.
    assert any(
        not all(
            (p1 == p2).all() for p1, p2 in zip(params[agent_ids[0]], params[other], strict=True)
        )
        for other in agent_ids[1:]
    )


def test_local_rounds_advance_monotonically(local_kwargs: dict[str, Any]) -> None:
    algo = LocalAlgorithm(**local_kwargs)
    algo.initialize()
    r1 = algo.run_next_action().completed_global_round
    r2 = algo.run_next_action().completed_global_round
    assert r1 == 1
    assert r2 == 2
