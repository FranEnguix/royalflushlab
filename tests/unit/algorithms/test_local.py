from __future__ import annotations

from typing import Any

import torch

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
    algorithm = LocalAlgorithm(**local_kwargs)
    algorithm.run_next_action()
    # The agents share starting weights, so only their own data and training
    # can make them differ; a shared model object would stay identical.
    vectors = [
        torch.nn.utils.parameters_to_vector(m.parameters())
        for m in algorithm.agent_models().values()
    ]
    assert all(not torch.equal(vectors[0], other) for other in vectors[1:])


def test_local_rounds_advance_monotonically(local_kwargs: dict[str, Any]) -> None:
    algo = LocalAlgorithm(**local_kwargs)
    algo.initialize()
    r1 = algo.run_next_action().completed_global_round
    r2 = algo.run_next_action().completed_global_round
    assert r1 == 1
    assert r2 == 2
