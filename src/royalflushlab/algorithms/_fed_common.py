"""Shared centralized coordinator-based FL machinery (FedAvg, FedProx).

Both algorithms share: server model ownership, sample-weighted averaging,
and the broadcast/train/upload/aggregate communication pattern for one
global round. They differ only in the local-training call (FedProx adds a
proximal term).
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch
from torch import nn

from royalflushlab.algorithms.base import ActionResult, Message, model_type_messages
from royalflushlab.algorithms.param_ops import clone_state_dict, weighted_sum
from royalflushlab.config.schemas.training import TrainingConfig
from royalflushlab.config.schemas.workload import ModelConfig
from royalflushlab.models.build import SHARED_INIT_OWNER_ID, build_agent_models, build_model
from royalflushlab.models.sizing import model_size_bytes
from royalflushlab.training.local_train import TrainResult

SERVER_OWNER_ID = "server"


class FedCoordinatorAlgorithm(ABC):
    round_kind = "global"
    requires_topology = False

    def __init__(
        self,
        *,
        agent_ids: list[str],
        agent_train_data: dict[str, tuple[torch.Tensor, torch.Tensor]],
        model_config: ModelConfig,
        model_type: str,
        training_config: TrainingConfig,
        input_shape: tuple[int, ...],
        num_classes: int,
        run_seed: int,
        device: torch.device,
    ) -> None:
        self.agent_ids = list(agent_ids)
        self.agent_train_data = agent_train_data
        self.model_config = model_config
        self.model_type = model_type
        self.training_config = training_config
        self.run_seed = run_seed
        self.device = device
        self.server_model: nn.Module = build_model(
            model_config,
            input_shape=input_shape,
            num_classes=num_classes,
            run_seed=run_seed,
            owner_id=SHARED_INIT_OWNER_ID,
        )
        self.agent_models_: dict[str, nn.Module] = build_agent_models(
            model_config,
            agent_ids=self.agent_ids,
            input_shape=input_shape,
            num_classes=num_classes,
            run_seed=run_seed,
            initial_weights=training_config.initial_weights,
        )
        self._model_bytes = model_size_bytes(self.server_model)
        self._round = 0
        self._call_index: dict[str, int] = dict.fromkeys(self.agent_ids, 0)
        self._round_reference_state: dict[str, torch.Tensor] = clone_state_dict(
            self.server_model.state_dict()
        )

    def initialize(self) -> ActionResult:
        return ActionResult()

    @abstractmethod
    def _train_agent(self, agent_id: str) -> TrainResult:
        """Train ``self.agent_models_[agent_id]`` in place; return work counts."""

    def run_next_action(self) -> ActionResult:
        broadcast_topic = "initial_model_distribution" if self._round == 0 else "server_broadcast"
        server_state = clone_state_dict(self.server_model.state_dict())
        for agent_id in self.agent_ids:
            self.agent_models_[agent_id].load_state_dict(server_state)

        broadcast_messages = model_type_messages(
            model_type=self.model_type,
            model_bytes=self._model_bytes,
            sender=SERVER_OWNER_ID,
            recipients=self.agent_ids,
            topic=broadcast_topic,
        )

        self._round_reference_state = server_state
        total_steps = 0
        total_samples = 0
        sample_counts: dict[str, int] = {}
        for agent_id in self.agent_ids:
            train_result = self._train_agent(agent_id)
            self._call_index[agent_id] += 1
            total_steps += train_result.optimizer_steps
            total_samples += train_result.training_samples
            sample_counts[agent_id] = train_result.training_samples

        upload_messages = tuple(
            Message(
                type=self.model_type,
                sender=agent_id,
                recipient=SERVER_OWNER_ID,
                topic="client_update",
                num_bytes=self._model_bytes,
            )
            for agent_id in self.agent_ids
        )

        total_samples_for_agg = sum(sample_counts.values())
        weights = {
            agent_id: sample_counts[agent_id] / total_samples_for_agg for agent_id in self.agent_ids
        }
        agent_states = {
            agent_id: self.agent_models_[agent_id].state_dict() for agent_id in self.agent_ids
        }
        new_server_state = weighted_sum(0.0, server_state, weights, agent_states)
        self.server_model.load_state_dict(new_server_state)

        self._round += 1
        return ActionResult(
            training_steps=total_steps,
            training_samples=total_samples,
            messages=broadcast_messages + upload_messages,
            completed_global_round=self._round,
            evaluation_agent_ids=(SERVER_OWNER_ID,),
        )

    def agent_models(self) -> dict[str, nn.Module]:
        return {SERVER_OWNER_ID: self.server_model}

    def is_finished(self) -> bool:
        return False
