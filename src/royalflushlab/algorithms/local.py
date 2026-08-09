"""`local`: agents train only on their own partition, without sharing parameters."""

from __future__ import annotations

import torch
from torch import nn

from royalflushlab.algorithms.base import ActionResult
from royalflushlab.config.schemas.training import TrainingConfig
from royalflushlab.config.schemas.workload import ModelConfig
from royalflushlab.models.build import build_model
from royalflushlab.training.local_train import train_local


class LocalAlgorithm:
    round_kind = "global"
    requires_topology = False

    def __init__(
        self,
        *,
        agent_ids: list[str],
        agent_train_data: dict[str, tuple[torch.Tensor, torch.Tensor]],
        model_config: ModelConfig,
        training_config: TrainingConfig,
        input_shape: tuple[int, ...],
        num_classes: int,
        run_seed: int,
        device: torch.device,
    ) -> None:
        self.agent_ids = list(agent_ids)
        self.agent_train_data = agent_train_data
        self.training_config = training_config
        self.run_seed = run_seed
        self.device = device
        self.models: dict[str, nn.Module] = {
            agent_id: build_model(
                model_config,
                input_shape=input_shape,
                num_classes=num_classes,
                run_seed=run_seed,
                owner_id=agent_id,
            )
            for agent_id in self.agent_ids
        }
        self._round = 0
        self._call_index: dict[str, int] = dict.fromkeys(self.agent_ids, 0)

    def initialize(self) -> ActionResult:
        return ActionResult()

    def run_next_action(self) -> ActionResult:
        total_steps = 0
        total_samples = 0
        for agent_id in self.agent_ids:
            features, labels = self.agent_train_data[agent_id]
            result = train_local(
                self.models[agent_id],
                features=features,
                labels=labels,
                training=self.training_config,
                epochs=self.training_config.local_epochs,
                run_seed=self.run_seed,
                owner_id=agent_id,
                call_index=self._call_index[agent_id],
                device=self.device,
            )
            self._call_index[agent_id] += 1
            total_steps += result.optimizer_steps
            total_samples += result.training_samples
        self._round += 1
        return ActionResult(
            training_steps=total_steps,
            training_samples=total_samples,
            completed_global_round=self._round,
            evaluation_agent_ids=tuple(self.agent_ids),
        )

    def agent_models(self) -> dict[str, nn.Module]:
        return dict(self.models)

    def is_finished(self) -> bool:
        return False
