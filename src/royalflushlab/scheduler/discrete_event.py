"""Deterministic discrete-event agent-activation scheduler.

Selects which agent acts next in an asynchronous algorithm's event loop.
Per design_decisions.md item 4, v1 implements no client-speed/availability
heterogeneity model, so every agent with an outstanding obligation is
equally eligible; the scheduler draws uniformly among eligible agents from
its own dedicated substream, independent of partner-selection substreams.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from royalflushlab.scheduler.partner_selection import sample_uniform


class DiscreteEventScheduler:
    """Draws the next acting agent from a dedicated scheduler RNG substream."""

    def __init__(self, rng: np.random.Generator) -> None:
        self._rng = rng

    def next_agent(self, eligible_agent_ids: Iterable[str]) -> str:
        """Select the next agent to activate among ``eligible_agent_ids``.

        Raises:
            ValueError: if no agent is eligible.
        """
        return sample_uniform(self._rng, list(eligible_agent_ids))
