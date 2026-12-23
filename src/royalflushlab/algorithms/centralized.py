"""`centralized`: one model trained on the union of the training partitions."""

from __future__ import annotations

import torch
from torch import nn

from royalflushlab.algorithms.base import ActionResult
from royalflushlab.config.schemas.training import TrainingConfig
from royalflushlab.config.schemas.workload import ModelConfig
from royalflushlab.models.build import SHARED_INIT_OWNER_ID, build_model
from royalflushlab.training.local_train import train_local

CENTRALIZED_OWNER_ID = "centralized"


class CentralizedAlgorithm:
    round_kind = "global"
    requires_topology = False

    def __init__(
        self,
        *,
        pooled_train_data: tuple[torch.Tensor, torch.Tensor],
        model_config: ModelConfig,
        training_config: TrainingConfig,
        input_shape: tuple[int, ...],
        num_classes: int,
        run_seed: int,
        device: torch.device,
    ) -> None:
        self.features, self.labels = pooled_train_data
        self.training_config = training_config
        self.run_seed = run_seed
        self.device = device
        self.model: nn.Module = build_model(
            model_config,
            input_shape=input_shape,
            num_classes=num_classes,
            run_seed=run_seed,
            owner_id=SHARED_INIT_OWNER_ID,
        )
        self._round = 0
        self._call_index = 0

    def initialize(self) -> ActionResult:
        return ActionResult()

    def run_next_action(self) -> ActionResult:
        result = train_local(
            self.model,
            features=self.features,
            labels=self.labels,
            training=self.training_config,
            epochs=self.training_config.local_epochs,
            run_seed=self.run_seed,
            owner_id=CENTRALIZED_OWNER_ID,
            call_index=self._call_index,
            device=self.device,
        )
        self._call_index += 1
        self._round += 1
        return ActionResult(
            training_steps=result.optimizer_steps,
            training_samples=result.training_samples,
            completed_global_round=self._round,
            evaluation_agent_ids=(CENTRALIZED_OWNER_ID,),
        )

    def agent_models(self) -> dict[str, nn.Module]:
        return {CENTRALIZED_OWNER_ID: self.model}

    def is_finished(self) -> bool:
        return False
