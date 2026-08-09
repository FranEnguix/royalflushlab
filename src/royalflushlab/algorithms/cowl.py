"""`cowl`: synchronous Consensus-weighted Learning (algorithms.tex, section "CowL")."""

from __future__ import annotations

import networkx as nx
import torch
from torch import nn

from royalflushlab.algorithms.base import DEGREE_MESSAGE_BYTES, ActionResult, Message
from royalflushlab.algorithms.mh_weights import mh_synchronous_weights
from royalflushlab.algorithms.param_ops import clone_state_dict, weighted_sum
from royalflushlab.config.schemas.training import TrainingConfig
from royalflushlab.config.schemas.workload import ModelConfig
from royalflushlab.models.build import build_model
from royalflushlab.models.sizing import model_size_bytes
from royalflushlab.training.local_train import train_local


class CowlAlgorithm:
    round_kind = "global"
    requires_topology = True

    def __init__(
        self,
        *,
        agent_ids: list[str],
        graph: nx.Graph,
        agent_train_data: dict[str, tuple[torch.Tensor, torch.Tensor]],
        model_config: ModelConfig,
        model_type: str,
        training_config: TrainingConfig,
        input_shape: tuple[int, ...],
        num_classes: int,
        run_seed: int,
        device: torch.device,
        consensus_iterations: int,
    ) -> None:
        self.agent_ids = list(agent_ids)
        self.graph = graph
        self.agent_train_data = agent_train_data
        self.model_type = model_type
        self.training_config = training_config
        self.run_seed = run_seed
        self.device = device
        self.consensus_iterations = consensus_iterations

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
        self.degrees = {agent_id: graph.degree[agent_id] for agent_id in self.agent_ids}
        self.weights = mh_synchronous_weights(graph, self.degrees)
        self._model_bytes = model_size_bytes(next(iter(self.models.values())))
        self._round = 0
        self._call_index: dict[str, int] = dict.fromkeys(self.agent_ids, 0)

    def _neighbor_exchange_messages(
        self, message_type: str, num_bytes: int, topic: str
    ) -> tuple[Message, ...]:
        messages: list[Message] = []
        for agent_id in self.agent_ids:
            for neighbor in self.graph.neighbors(agent_id):
                messages.append(
                    Message(
                        type=message_type,
                        sender=agent_id,
                        recipient=neighbor,
                        topic=topic,
                        num_bytes=num_bytes,
                    )
                )
        return tuple(messages)

    def initialize(self) -> ActionResult:
        messages = self._neighbor_exchange_messages(
            "degree", DEGREE_MESSAGE_BYTES, "degree_initial_exchange"
        )
        return ActionResult(messages=messages)

    def run_next_action(self) -> ActionResult:
        total_steps = 0
        total_samples = 0
        messages: list[Message] = []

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

        for _ in range(self.consensus_iterations):
            messages.extend(
                self._neighbor_exchange_messages(
                    self.model_type, self._model_bytes, "consensus_exchange"
                )
            )
            old_states = {
                agent_id: clone_state_dict(self.models[agent_id].state_dict())
                for agent_id in self.agent_ids
            }
            for agent_id in self.agent_ids:
                row = self.weights[agent_id]
                neighbor_weights = {n: w for n, w in row.items() if n != agent_id}
                new_state = weighted_sum(
                    row[agent_id], old_states[agent_id], neighbor_weights, old_states
                )
                self.models[agent_id].load_state_dict(new_state)

        self._round += 1
        return ActionResult(
            training_steps=total_steps,
            training_samples=total_samples,
            messages=tuple(messages),
            completed_global_round=self._round,
            evaluation_agent_ids=tuple(self.agent_ids),
            consensus_iteration=self.consensus_iterations,
        )

    def agent_models(self) -> dict[str, nn.Module]:
        return dict(self.models)

    def is_finished(self) -> bool:
        return False
