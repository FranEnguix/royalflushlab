"""Natural ``global_round`` / per-agent ``local_round`` coordinates.

These are activity coordinates, not configured termination horizons: they
advance as algorithms complete rounds and stop only when the budget
controller reports success.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class RoundTracker:
    """Tracks the shared ``global_round`` and per-agent ``local_round`` counters."""

    global_round: int = 0
    local_rounds: dict[str, int] = field(default_factory=dict)

    def advance_global_round(self) -> int:
        self.global_round += 1
        return self.global_round

    def advance_local_round(self, agent_id: str) -> int:
        self.local_rounds[agent_id] = self.local_rounds.get(agent_id, 0) + 1
        return self.local_rounds[agent_id]

    def local_round(self, agent_id: str) -> int:
        return self.local_rounds.get(agent_id, 0)
