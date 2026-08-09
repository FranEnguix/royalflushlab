from __future__ import annotations

from typing import Any

import torch

from royalflushlab.algorithms.centralized import CENTRALIZED_OWNER_ID, CentralizedAlgorithm


def _pooled_data() -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(0)
    features = torch.randn(32, 2, generator=generator)
    labels = torch.randint(0, 2, (32,), generator=generator)
    return features, labels


def _centralized_kwargs(local_kwargs: dict[str, Any]) -> dict[str, Any]:
    kwargs = dict(local_kwargs)
    del kwargs["agent_ids"]
    del kwargs["agent_train_data"]
    return kwargs


def test_centralized_owns_one_model(local_kwargs: dict[str, Any]) -> None:
    algo = CentralizedAlgorithm(
        pooled_train_data=_pooled_data(), **_centralized_kwargs(local_kwargs)
    )
    models = algo.agent_models()
    assert set(models) == {CENTRALIZED_OWNER_ID}


def test_centralized_never_communicates(local_kwargs: dict[str, Any]) -> None:
    algo = CentralizedAlgorithm(
        pooled_train_data=_pooled_data(), **_centralized_kwargs(local_kwargs)
    )
    algo.initialize()
    action = algo.run_next_action()
    assert action.messages == ()
    assert action.completed_global_round == 1
    assert action.evaluation_agent_ids == (CENTRALIZED_OWNER_ID,)
