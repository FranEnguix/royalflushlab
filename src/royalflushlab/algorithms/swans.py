"""`swans`: ACowL whose agents skip exchanges with neighbors that have different data.

Before training, neighbors exchange one label-free fingerprint of their data.
An agent then picks a neighbor at random, as in ACowL, and exchanges models with
a probability that falls with the distance between their fingerprints. A
skipped interaction sends nothing, but counts as one of the ``H`` interactions.
Exchanged models are averaged with the Metropolis-Hastings weight.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from royalflushlab.algorithms.acowl import AcowlAlgorithm
from royalflushlab.algorithms.base import ActionResult, Message
from royalflushlab.algorithms.fingerprint import (
    Fingerprint,
    compute_fingerprint,
    fingerprint_distance,
)
from royalflushlab.config.schemas.training import PER_AGENT_INITIAL_WEIGHTS
from royalflushlab.randomness import exchange_decision_rng


class SwansAlgorithm(AcowlAlgorithm):
    def __init__(
        self,
        *,
        distance_sensitivity: float,
        minimum_exchange_probability: float,
        exploration_rounds: int = 0,
        **acowl_arguments: Any,
    ) -> None:
        super().__init__(**acowl_arguments)
        if self.training_config.initial_weights == PER_AGENT_INITIAL_WEIGHTS:
            raise ValueError(
                "swans needs initial_weights: shared, because fingerprints made with "
                "different starting weights cannot be compared."
            )
        self.distance_sensitivity = distance_sensitivity
        self.minimum_exchange_probability = minimum_exchange_probability
        self.exploration_rounds = exploration_rounds
        self.fingerprint_bytes = 0
        self.distances: dict[frozenset[str], float] = {}
        self._local_rounds = dict.fromkeys(self.agent_ids, 0)
        self._decision_rngs: dict[str, np.random.Generator] = {
            agent_id: exchange_decision_rng(self.run_seed, agent_id) for agent_id in self.agent_ids
        }

    def initialize(self) -> ActionResult:
        degrees = super().initialize()
        fingerprints: dict[str, Fingerprint] = {
            agent_id: compute_fingerprint(
                self.models[agent_id], self.agent_train_data[agent_id][0], device=self.device
            )
            for agent_id in self.agent_ids
        }
        self.distances = {
            frozenset(edge): fingerprint_distance(fingerprints[edge[0]], fingerprints[edge[1]])
            for edge in self.graph.edges
        }
        self.fingerprint_bytes = next(iter(fingerprints.values())).num_bytes
        messages = tuple(
            Message(
                type="fingerprint",
                sender=agent_id,
                recipient=neighbor,
                topic="fingerprint_exchange",
                num_bytes=fingerprints[agent_id].num_bytes,
            )
            for agent_id in self.agent_ids
            for neighbor in self.graph.neighbors(agent_id)
        )
        return ActionResult(messages=(*degrees.messages, *messages))

    def exchange_probability(self, initiator: str, partner: str) -> float:
        """At least the minimum, and 1 when the two agents' data look alike.

        With ``exploration_rounds``, the minimum starts at 1 and falls linearly
        over the initiator's first local rounds.
        """
        minimum = self.minimum_exchange_probability
        if self.exploration_rounds:
            remaining = 1 - self._local_rounds[initiator] / self.exploration_rounds
            minimum = max(minimum, remaining)
        distance = self.distances[frozenset((initiator, partner))]
        return minimum + (1 - minimum) * math.exp(-self.distance_sensitivity * distance)

    def _accepts_exchange(self, initiator: str, partner: str) -> bool:
        draw = self._decision_rngs[initiator].random()
        return bool(draw < self.exchange_probability(initiator, partner))

    def _do_consensus_interaction(self, initiator: str) -> ActionResult:
        result = super()._do_consensus_interaction(initiator)
        if result.completed_local_round_agent is not None:
            self._local_rounds[initiator] += 1
        return result
