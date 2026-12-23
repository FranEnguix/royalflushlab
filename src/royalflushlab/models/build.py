"""Model construction: registry dispatch plus deterministic initialization."""

from __future__ import annotations

from math import prod

import torch
from torch import nn

from royalflushlab.config.schemas.training import PER_AGENT_INITIAL_WEIGHTS
from royalflushlab.config.schemas.workload import ModelConfig
from royalflushlab.models.cnn import SmallCNN
from royalflushlab.models.mlp import MLP
from royalflushlab.models.mobilenet import build_mobilenet_v3_small
from royalflushlab.models.resnet import SmallResNet
from royalflushlab.randomness import model_init_rng
from royalflushlab.registries.models import get_model_info

SHARED_INIT_OWNER_ID = "shared_init"
"""Owner of the starting weights that every algorithm uses for one run seed."""


def _construct(
    model_config: ModelConfig, *, input_shape: tuple[int, ...], num_classes: int
) -> nn.Module:
    info = get_model_info(model_config.name)
    dropout = model_config.dropout or 0.0
    if info.family == "mlp":
        return MLP(
            input_dim=prod(input_shape),
            hidden_sizes=info.hidden_sizes,
            num_classes=num_classes,
            dropout=dropout,
        )
    if info.family == "cnn":
        return SmallCNN(in_channels=input_shape[0], num_classes=num_classes, dropout=dropout)
    if info.family == "mobilenet":
        return build_mobilenet_v3_small(in_channels=input_shape[0], num_classes=num_classes)
    if info.family == "resnet":
        return SmallResNet(
            in_channels=input_shape[0],
            num_classes=num_classes,
            blocks_per_stage=1,
            dropout=dropout,
        )
    raise ValueError(
        f"Unhandled model family '{info.family}'."
    )  # pragma: no cover - registry-guarded


def build_model(
    model_config: ModelConfig,
    *,
    input_shape: tuple[int, ...],
    num_classes: int,
    run_seed: int,
    owner_id: str,
) -> nn.Module:
    """Construct a model with parameters deterministically initialized from the run seed.

    Uses ``torch.random.fork_rng`` so construction does not leak RNG state
    into (or read state left by) any other part of the run.
    """
    seed = int(model_init_rng(run_seed, owner_id).integers(0, 2**31 - 1))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = _construct(model_config, input_shape=input_shape, num_classes=num_classes)
    return model


def build_agent_models(
    model_config: ModelConfig,
    *,
    agent_ids: list[str],
    input_shape: tuple[int, ...],
    num_classes: int,
    run_seed: int,
    initial_weights: str,
) -> dict[str, nn.Module]:
    """One independent model per agent, all with the same starting weights.

    Averaging models that started from different weights damages them, and the
    coalition algorithms would compare starting weights instead of what the
    agents learned. ``initial_weights="per_agent"`` gives each agent its own.
    """
    per_agent = initial_weights == PER_AGENT_INITIAL_WEIGHTS
    return {
        agent_id: build_model(
            model_config,
            input_shape=input_shape,
            num_classes=num_classes,
            run_seed=run_seed,
            owner_id=agent_id if per_agent else SHARED_INIT_OWNER_ID,
        )
        for agent_id in agent_ids
    }
