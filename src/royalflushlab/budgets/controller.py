"""Budget controller: cumulative counters, applicability, and atomic crossing.

The controller starts counting after common dataset/model/topology setup
and before algorithm-specific warmup/bootstrap (design doc). Consensus-step
warmup, semantic bootstrap, local training, consensus, and degree exchange
all count toward whichever budgets are applicable to the running algorithm.
"""

from __future__ import annotations

from dataclasses import dataclass

from royalflushlab.budgets.clock import PausableClock
from royalflushlab.config.schemas.budgets import BudgetsConfig

BUDGET_NAMES: tuple[str, ...] = (
    "training_examples",
    "algorithm_time_seconds",
    "communication_bytes",
    "message_count",
)


@dataclass
class BudgetCounters:
    training_examples: int = 0
    algorithm_time_seconds: float = 0.0
    communication_bytes: int = 0
    message_count: int = 0

    def value(self, name: str) -> float:
        return float(getattr(self, name))


class BudgetController:
    """Tracks cumulative budget counters and reports atomic target crossings."""

    def __init__(
        self,
        *,
        targets: BudgetsConfig,
        applicable_budgets: tuple[str, ...],
        clock: PausableClock,
        required_budgets: tuple[str, ...] | None = None,
    ) -> None:
        unknown = set(applicable_budgets) - set(BUDGET_NAMES)
        if unknown:
            raise ValueError(f"Unknown applicable budget name(s): {sorted(unknown)}")
        if "training_examples" in applicable_budgets and targets.training_examples is None:
            raise ValueError("Resolve training_passes before building the controller.")
        required = applicable_budgets if required_budgets is None else required_budgets
        if not required or not set(required) <= set(applicable_budgets):
            raise ValueError("required_budgets must be some of the applicable budgets.")
        self.targets = targets
        self.required_budgets = frozenset(required)
        self.applicable_budgets = frozenset(applicable_budgets)
        self._clock = clock
        self.counters = BudgetCounters()
        self._crossed: set[str] = set()

    def record_training_examples(self, count: int) -> None:
        if count < 0:
            raise ValueError("count must be non-negative.")
        self.counters.training_examples += count

    def record_communication(self, *, num_bytes: int, num_messages: int) -> None:
        if num_bytes < 0 or num_messages < 0:
            raise ValueError("num_bytes and num_messages must be non-negative.")
        self.counters.communication_bytes += num_bytes
        self.counters.message_count += num_messages

    def _target_value(self, name: str) -> float:
        return float(getattr(self.targets, name))

    def complete_action(self) -> frozenset[str]:
        """Call once after a complete, atomic algorithmic action.

        Samples the pausable algorithm clock into
        ``counters.algorithm_time_seconds`` and returns every applicable
        budget name that is newly crossed (reaches or exceeds its target)
        by the current cumulative state and was not already reported as
        crossed. Several targets crossed by the same action are returned
        together, so callers can capture one system-state snapshot for all
        of them.
        """
        self.counters.algorithm_time_seconds = self._clock.elapsed()
        newly_crossed = set()
        for name in self.applicable_budgets:
            if name in self._crossed:
                continue
            if self.counters.value(name) >= self._target_value(name):
                newly_crossed.add(name)
        self._crossed |= newly_crossed
        return frozenset(newly_crossed)

    @property
    def crossed_budgets(self) -> frozenset[str]:
        return frozenset(self._crossed)

    def all_required_crossed(self) -> bool:
        """True once every budget the run must reach has been reached (run success)."""
        return self.required_budgets <= self._crossed
