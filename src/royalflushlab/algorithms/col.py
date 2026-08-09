"""`col`: synchronous Consensus-based Learning (algorithms.tex, section "CoL")."""

from __future__ import annotations

import networkx as nx
import torch
from torch import nn

from royalflushlab.algorithms.base import EPSILON_MESSAGE_BYTES, ActionResult, Message
from royalflushlab.algorithms.consensus_step import initial_epsilon, synchronous_epsilon_sweep
from royalflushlab.algorithms.param_ops import clone_state_dict, weighted_sum
from royalflushlab.config.schemas.training import TrainingConfig
from royalflushlab.config.schemas.workload import ModelConfig
from royalflushlab.models.build import build_model
from royalflushlab.models.sizing import model_size_bytes
from royalflushlab.training.local_train import train_local


class ColAlgorithm:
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
        consensus_step_warmup_iterations: int,
    ) -> None:
        self.agent_ids = list(agent_ids)
        self.graph = graph
        self.agent_train_data = agent_train_data
        self.model_type = model_type
        self.training_config = training_config
        self.run_seed = run_seed
        self.device = device
        self.consensus_iterations = consensus_iterations
        self.consensus_step_warmup_iterations = consensus_step_warmup_iterations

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
        self.epsilons = {
            agent_id: initial_epsilon(self.degrees[agent_id]) for agent_id in self.agent_ids
        }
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
        messages: list[Message] = []
        for _ in range(self.consensus_step_warmup_iterations):
            messages.extend(
                self._neighbor_exchange_messages(
                    "epsilon", EPSILON_MESSAGE_BYTES, "consensus_step_warmup"
                )
            )
            self.epsilons = synchronous_epsilon_sweep(self.epsilons, self.graph)
        return ActionResult(messages=tuple(messages))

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
            messages.extend(
                self._neighbor_exchange_messages(
                    "epsilon", EPSILON_MESSAGE_BYTES, "consensus_exchange"
                )
            )
            old_states = {
                agent_id: clone_state_dict(self.models[agent_id].state_dict())
                for agent_id in self.agent_ids
            }
            old_epsilons = dict(self.epsilons)
            self.epsilons = synchronous_epsilon_sweep(old_epsilons, self.graph)

            for agent_id in self.agent_ids:
                neighbor_ids = list(self.graph.neighbors(agent_id))
                eps_i = self.epsilons[agent_id]
                self_weight = 1.0 - eps_i * len(neighbor_ids)
                neighbor_weights = dict.fromkeys(neighbor_ids, eps_i)
                new_state = weighted_sum(
                    self_weight, old_states[agent_id], neighbor_weights, old_states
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
