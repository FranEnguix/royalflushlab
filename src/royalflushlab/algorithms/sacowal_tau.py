"""`sim_sacowal_tau` / `dis_sacowal_tau`: Sim-/Dis-SACowaL-tau, the
MH-weighted counterpart of Sim-/Dis-SACoaL-tau (algorithms.tex, section
"Sim-SACowaL-tau and Dis-SACowaL-tau"). No consensus-step warmup.
"""

from __future__ import annotations

import copy

import networkx as nx
import torch
from torch import nn

from royalflushlab.algorithms._coalition_common import (
    Orientation,
    orientation_scores,
    run_semantic_bootstrap,
    threshold_coalition,
)
from royalflushlab.algorithms.base import ActionResult, Message
from royalflushlab.algorithms.compatibility import compatibility_score
from royalflushlab.algorithms.mh_weights import mh_edge_weight
from royalflushlab.algorithms.param_ops import clone_state_dict, convex_combine, flatten_state_dict
from royalflushlab.config.schemas.training import TrainingConfig
from royalflushlab.config.schemas.workload import ModelConfig
from royalflushlab.models.build import build_model
from royalflushlab.models.sizing import model_size_bytes
from royalflushlab.randomness import coalition_selection_rng, scheduler_rng
from royalflushlab.scheduler.discrete_event import DiscreteEventScheduler
from royalflushlab.scheduler.partner_selection import sample_coalition_biased
from royalflushlab.scheduler.rounds import RoundTracker
from royalflushlab.training.local_train import train_local


class SacowalTauAlgorithm:
    """Shared driver for ``sim_sacowal_tau`` and ``dis_sacowal_tau``: the
    orientation parameter ``eta`` selects which neighbors the threshold
    coalition rule prioritizes, everything else (MH pairwise weight, no
    consensus-step warmup, semantic bootstrap) is identical to
    :mod:`royalflushlab.algorithms.sacowal_kappa`."""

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
        bootstrap_epochs: int,
        similarity_function: str,
        intra_coalition_probability: float,
        eta: Orientation,
        tau: float,
    ) -> None:
        self.agent_ids = list(agent_ids)
        self.graph = graph
        self.agent_train_data = agent_train_data
        self.model_type = model_type
        self.training_config = training_config
        self.run_seed = run_seed
        self.device = device
        self.consensus_iterations = consensus_iterations
        self.bootstrap_epochs = bootstrap_epochs
        self.similarity_function = similarity_function
        self.p_in = intra_coalition_probability
        self.eta = eta
        self.tau = tau

        # SACowaL forms coalitions by comparing agents' raw parameters, so
        # every agent must start from the same weights -- otherwise a
        # coalition decision reflects who received similar random
        # initializations rather than who is semantically compatible. One
        # shared model is built and deep-copied per agent instead of giving
        # each agent its own `owner_id`-derived (and therefore different)
        # initialization.
        shared_model = build_model(
            model_config,
            input_shape=input_shape,
            num_classes=num_classes,
            run_seed=run_seed,
            owner_id="shared_init",
        )
        self.models: dict[str, nn.Module] = {
            agent_id: copy.deepcopy(shared_model) for agent_id in self.agent_ids
        }
        self.degrees = {agent_id: graph.degree[agent_id] for agent_id in self.agent_ids}
        self._model_bytes = model_size_bytes(next(iter(self.models.values())))
        self._scheduler = DiscreteEventScheduler(scheduler_rng(run_seed))
        self._coalition_rngs = {
            agent_id: coalition_selection_rng(run_seed, agent_id) for agent_id in self.agent_ids
        }
        self.round_tracker = RoundTracker()
        self._call_index: dict[str, int] = dict.fromkeys(self.agent_ids, 0)
        self._pending_training = dict.fromkeys(self.agent_ids, True)
        self._consensus_count: dict[str, int] = dict.fromkeys(self.agent_ids, 0)
        self.cache: dict[str, dict[str, float]] = {agent_id: {} for agent_id in self.agent_ids}
        self._coalitions: dict[str, tuple[list[str], list[str]]] = {}

    def initialize(self) -> ActionResult:
        bootstrap_result, cache = run_semantic_bootstrap(
            agent_ids=self.agent_ids,
            graph=self.graph,
            models=self.models,
            agent_train_data=self.agent_train_data,
            training_config=self.training_config,
            bootstrap_epochs=self.bootstrap_epochs,
            run_seed=self.run_seed,
            device=self.device,
            call_index=self._call_index,
            similarity_function=self.similarity_function,
            model_type=self.model_type,
            model_bytes=self._model_bytes,
            epsilons=None,
            exchange_degree=True,
        )
        self.cache = cache
        return bootstrap_result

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

        neighbors = list(self.graph.neighbors(agent_id))
        scores = orientation_scores(self.cache[agent_id], self.eta)
        self._coalitions[agent_id] = threshold_coalition(neighbors, scores, self.tau)

        return ActionResult(
            training_steps=result.optimizer_steps,
            training_samples=result.training_samples,
            acting_agent_id=agent_id,
        )

    def _do_consensus_interaction(self, initiator: str) -> ActionResult:
        intra, out = self._coalitions[initiator]
        partner = sample_coalition_biased(
            self._coalition_rngs[initiator], intra=intra, out=out, p_in=self.p_in
        )

        state_i = clone_state_dict(self.models[initiator].state_dict())
        state_j = clone_state_dict(self.models[partner].state_dict())

        score = compatibility_score(
            self.similarity_function, flatten_state_dict(state_i), flatten_state_dict(state_j)
        )
        self.cache[initiator][partner] = score
        self.cache[partner][initiator] = score

        weight = mh_edge_weight(self.degrees[initiator], self.degrees[partner])
        self.models[initiator].load_state_dict(convex_combine(state_i, state_j, weight))
        self.models[partner].load_state_dict(convex_combine(state_j, state_i, weight))

        messages = (
            Message(self.model_type, initiator, partner, "consensus_exchange", self._model_bytes),
            Message(self.model_type, partner, initiator, "consensus_exchange", self._model_bytes),
        )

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
