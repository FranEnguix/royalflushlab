"""Shared tiny fixtures for algorithm-driver tests."""

from __future__ import annotations

from typing import Any

import networkx as nx
import pytest
import torch

from royalflushlab.config.schemas.training import TrainingConfig
from royalflushlab.config.schemas.workload import ModelConfig

MODEL_TYPE = "mlp4"
INPUT_SHAPE = (2,)
NUM_CLASSES = 2


def make_training_config(**overrides: object) -> TrainingConfig:
    base = {
        "local_epochs": 1,
        "optimizer": "adam",
        "loss": "cross_entropy",
        "lr": 0.01,
        "weight_decay": 0.0,
        "batch_size": 8,
    }
    base.update(overrides)
    return TrainingConfig(**base)  # type: ignore[arg-type]


def make_model_config() -> ModelConfig:
    return ModelConfig(name=MODEL_TYPE, dropout=None)


def make_agent_train_data(
    agent_ids: list[str], *, n_per_agent: int = 16
) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    data = {}
    for i, agent_id in enumerate(agent_ids):
        generator = torch.Generator().manual_seed(i)
        features = torch.randn(n_per_agent, INPUT_SHAPE[0], generator=generator)
        labels = torch.randint(0, NUM_CLASSES, (n_per_agent,), generator=generator)
        data[agent_id] = (features, labels)
    return data


def make_ring_graph(agent_ids: list[str]) -> nx.Graph:
    graph = nx.cycle_graph(len(agent_ids))
    return nx.relabel_nodes(graph, dict(enumerate(agent_ids)))


@pytest.fixture
def agent_ids() -> list[str]:
    return ["a1", "a2", "a3", "a4"]


@pytest.fixture
def ring_graph(agent_ids: list[str]) -> nx.Graph:
    return make_ring_graph(agent_ids)


@pytest.fixture
def agent_train_data(agent_ids: list[str]) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    return make_agent_train_data(agent_ids)


@pytest.fixture
def common_kwargs(
    agent_ids: list[str], agent_train_data: dict[str, tuple[torch.Tensor, torch.Tensor]]
) -> dict[str, Any]:
    return {
        "agent_ids": agent_ids,
        "agent_train_data": agent_train_data,
        "model_config": make_model_config(),
        "model_type": MODEL_TYPE,
        "training_config": make_training_config(),
        "input_shape": INPUT_SHAPE,
        "num_classes": NUM_CLASSES,
        "run_seed": 42,
        "device": torch.device("cpu"),
    }


@pytest.fixture
def local_kwargs(common_kwargs: dict[str, Any]) -> dict[str, Any]:
    """``common_kwargs`` without ``model_type``, for the non-communicating
    ``local``/``centralized`` algorithms, which take no model-type parameter."""
    kwargs = dict(common_kwargs)
    del kwargs["model_type"]
    return kwargs
