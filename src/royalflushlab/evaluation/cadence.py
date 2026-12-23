"""When to evaluate an algorithm whose agents finish their rounds one by one."""

from __future__ import annotations


class RoundCadence:
    """Reports when training worth one more round of every agent is complete.

    Evaluating all agents each time a single one finishes a local round would
    give an asynchronous run ``num_agents`` times as many evaluations as a
    synchronous one, and as many more candidates for its best-validation
    checkpoint.
    """

    def __init__(self, *, examples_per_round: int) -> None:
        if examples_per_round <= 0:
            raise ValueError("examples_per_round must be positive.")
        self._examples_per_round = examples_per_round
        self._rounds_evaluated = 0

    def is_due(self, training_examples: int) -> bool:
        """Whether a new multiple of ``examples_per_round`` was reached since the last one."""
        rounds = training_examples // self._examples_per_round
        if rounds <= self._rounds_evaluated:
            return False
        self._rounds_evaluated = rounds
        return True
