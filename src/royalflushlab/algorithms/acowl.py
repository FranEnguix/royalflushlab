"""`acowl`: asynchronous Consensus-weighted Learning (algorithms.tex, section "ACowL").

Degrees are exchanged once at initialization and cached thereafter (the
topology is static in v1, per design_decisions.md item 4), so ordinary
consensus interactions carry only the model payload.
"""

from __future__ import annotations

import networkx as nx
import torch
from torch import nn

from royalflushlab.algorithms.base import DEGREE_MESSAGE_BYTES, ActionResult, Message
from royalflushlab.algorithms.mh_weights import mh_edge_weight
from royalflushlab.algorithms.param_ops import clone_state_dict, convex_combine
from royalflushlab.config.schemas.training import TrainingConfig
from royalflushlab.config.schemas.workload import ModelConfig
from royalflushlab.models.build import build_agent_models
from royalflushlab.models.sizing import model_size_bytes
from royalflushlab.randomness import partner_selection_rng, scheduler_rng
from royalflushlab.scheduler.discrete_event import DiscreteEventScheduler
from royalflushlab.scheduler.partner_selection import sample_uniform
from royalflushlab.scheduler.rounds import RoundTracker
from royalflushlab.training.local_train import train_local


class AcowlAlgorithm:
    round_kind = "local"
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

        self.models: dict[str, nn.Module] = build_agent_models(
            model_config,
            agent_ids=self.agent_ids,
            input_shape=input_shape,
            num_classes=num_classes,
            run_seed=run_seed,
            initial_weights=training_config.initial_weights,
        )
        self.degrees = {agent_id: graph.degree[agent_id] for agent_id in self.agent_ids}
        self._model_bytes = model_size_bytes(next(iter(self.models.values())))
        self._scheduler = DiscreteEventScheduler(scheduler_rng(run_seed))
        self._partner_rngs = {
            agent_id: partner_selection_rng(run_seed, agent_id) for agent_id in self.agent_ids
        }
        self.round_tracker = RoundTracker()
        self._call_index: dict[str, int] = dict.fromkeys(self.agent_ids, 0)
        self._pending_training = dict.fromkeys(self.agent_ids, True)
        self._consensus_count: dict[str, int] = dict.fromkeys(self.agent_ids, 0)

    def _sample_partner(self, agent_id: str) -> str:
        neighbors = list(self.graph.neighbors(agent_id))
        return sample_uniform(self._partner_rngs[agent_id], neighbors)

    def initialize(self) -> ActionResult:
        messages: list[Message] = []
        for agent_id in self.agent_ids:
            for neighbor in self.graph.neighbors(agent_id):
                messages.append(
                    Message(
                        "degree",
                        agent_id,
                        neighbor,
                        "degree_initial_exchange",
                        DEGREE_MESSAGE_BYTES,
                    )
                )
        return ActionResult(messages=tuple(messages))

    def _do_training(self, agent_id: str) -> ActionResult:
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
        self._pending_training[agent_id] = False
        self._consensus_count[agent_id] = 0
        return ActionResult(
            training_steps=result.optimizer_steps,
            training_samples=result.training_samples,
            acting_agent_id=agent_id,
        )

    def _accepts_exchange(self, initiator: str, partner: str) -> bool:
        """Whether the pair exchanges models. Always, except in subclasses."""
        return True

    def _exchange(self, initiator: str, partner: str) -> tuple[Message, ...]:
        messages = (
            Message(self.model_type, initiator, partner, "consensus_exchange", self._model_bytes),
            Message(self.model_type, partner, initiator, "consensus_exchange", self._model_bytes),
        )
        weight = mh_edge_weight(self.degrees[initiator], self.degrees[partner])

        state_i = clone_state_dict(self.models[initiator].state_dict())
        state_j = clone_state_dict(self.models[partner].state_dict())
        self.models[initiator].load_state_dict(convex_combine(state_i, state_j, weight))
        self.models[partner].load_state_dict(convex_combine(state_j, state_i, weight))
        return messages

    def _do_consensus_interaction(self, initiator: str) -> ActionResult:
        partner = self._sample_partner(initiator)
        messages: tuple[Message, ...] = ()
        if self._accepts_exchange(initiator, partner):
            messages = self._exchange(initiator, partner)

        self._consensus_count[initiator] += 1
        completed_agent = None
        evaluation_agents: tuple[str, ...] = ()
        if self._consensus_count[initiator] == self.consensus_iterations:
            self._pending_training[initiator] = True
            self.round_tracker.advance_local_round(initiator)
            completed_agent = initiator
            evaluation_agents = tuple(self.agent_ids)

        return ActionResult(
            messages=messages,
            completed_local_round_agent=completed_agent,
            evaluation_agent_ids=evaluation_agents,
            acting_agent_id=initiator,
            consensus_iteration=self._consensus_count[initiator],
        )

    def run_next_action(self) -> ActionResult:
        acting_agent = self._scheduler.next_agent(self.agent_ids)
        if self._pending_training[acting_agent]:
            return self._do_training(acting_agent)
        return self._do_consensus_interaction(acting_agent)

    def agent_models(self) -> dict[str, nn.Module]:
        return dict(self.models)

    def is_finished(self) -> bool:
        return False
