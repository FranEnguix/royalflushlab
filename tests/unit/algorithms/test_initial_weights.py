from __future__ import annotations

from typing import Any

import pytest
import torch

from royalflushlab.algorithms.centralized import CentralizedAlgorithm
from royalflushlab.algorithms.fedavg import FedAvgAlgorithm
from royalflushlab.algorithms.local import LocalAlgorithm
from royalflushlab.config.errors import ConfigValidationError
from royalflushlab.config.schemas.training import TrainingConfig
from royalflushlab.models.build import build_agent_models
from tests.unit.algorithms.conftest import (
    INPUT_SHAPE,
    NUM_CLASSES,
    make_model_config,
    make_training_config,
)


def _vector(model: torch.nn.Module) -> torch.Tensor:
    return torch.nn.utils.parameters_to_vector(model.parameters()).detach()


def _models(initial_weights: str, *, run_seed: int = 1) -> dict[str, torch.nn.Module]:
    return build_agent_models(
        make_model_config(),
        agent_ids=["a1", "a2"],
        input_shape=INPUT_SHAPE,
        num_classes=NUM_CLASSES,
        run_seed=run_seed,
        initial_weights=initial_weights,
    )


def test_shared_weights_are_equal_but_the_models_are_independent() -> None:
    models = _models("shared")
    assert torch.equal(_vector(models["a1"]), _vector(models["a2"]))
    before = _vector(models["a2"]).clone()
    with torch.no_grad():
        for parameter in models["a1"].parameters():
            parameter.add_(1)
    assert torch.equal(_vector(models["a2"]), before)


def test_shared_weights_change_with_the_run_seed() -> None:
    assert not torch.equal(
        _vector(_models("shared")["a1"]), _vector(_models("shared", run_seed=2)["a1"])
    )


def test_per_agent_weights_differ() -> None:
    models = _models("per_agent")
    assert not torch.equal(_vector(models["a1"]), _vector(models["a2"]))


def test_per_agent_option_reaches_the_algorithm(local_kwargs: dict[str, Any]) -> None:
    kwargs = {**local_kwargs, "training_config": make_training_config(initial_weights="per_agent")}
    models = LocalAlgorithm(**kwargs).agent_models()
    assert not torch.equal(_vector(models["a1"]), _vector(models["a2"]))


def test_single_model_algorithms_start_from_the_same_weights_as_the_agents(
    common_kwargs: dict[str, Any], local_kwargs: dict[str, Any]
) -> None:
    agent = _vector(LocalAlgorithm(**local_kwargs).agent_models()["a1"])
    central_kwargs = {
        k: v for k, v in local_kwargs.items() if k not in ("agent_ids", "agent_train_data")
    }
    data = local_kwargs["agent_train_data"]["a1"]
    centralized = CentralizedAlgorithm(pooled_train_data=data, **central_kwargs)
    assert torch.equal(_vector(centralized.model), agent)
    assert torch.equal(_vector(FedAvgAlgorithm(**common_kwargs).server_model), agent)


def test_schema_defaults_to_shared_and_rejects_other_values() -> None:
    raw = make_training_config().to_dict()
    assert raw.pop("initial_weights") == "shared"
    assert TrainingConfig.from_dict(raw).initial_weights == "shared"
    with pytest.raises(ConfigValidationError, match="initial_weights"):
        TrainingConfig.from_dict({**raw, "initial_weights": "random"})
