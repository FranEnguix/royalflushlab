from __future__ import annotations

import pytest

from royalflushlab.randomness import scheduler_rng
from royalflushlab.scheduler.discrete_event import DiscreteEventScheduler


def test_deterministic_replay_same_seed() -> None:
    seq_1 = []
    scheduler_1 = DiscreteEventScheduler(scheduler_rng(1))
    agents = ["a3", "a1", "a2"]
    for _ in range(20):
        seq_1.append(scheduler_1.next_agent(agents))

    seq_2 = []
    scheduler_2 = DiscreteEventScheduler(scheduler_rng(1))
    for _ in range(20):
        seq_2.append(scheduler_2.next_agent(agents))

    assert seq_1 == seq_2


def test_different_seed_changes_replay() -> None:
    scheduler_1 = DiscreteEventScheduler(scheduler_rng(1))
    scheduler_2 = DiscreteEventScheduler(scheduler_rng(2))
    agents = ["a1", "a2", "a3", "a4"]
    seq_1 = [scheduler_1.next_agent(agents) for _ in range(20)]
    seq_2 = [scheduler_2.next_agent(agents) for _ in range(20)]
    assert seq_1 != seq_2


def test_input_order_does_not_affect_draw() -> None:
    scheduler_1 = DiscreteEventScheduler(scheduler_rng(5))
    scheduler_2 = DiscreteEventScheduler(scheduler_rng(5))
    result_1 = scheduler_1.next_agent(["a1", "a2", "a3"])
    result_2 = scheduler_2.next_agent(["a3", "a1", "a2"])  # same set, different order
    assert result_1 == result_2


def test_only_eligible_agents_are_ever_selected() -> None:
    scheduler = DiscreteEventScheduler(scheduler_rng(9))
    eligible = ["a2", "a4"]
    for _ in range(50):
        assert scheduler.next_agent(eligible) in eligible


def test_no_eligible_agents_raises() -> None:
    scheduler = DiscreteEventScheduler(scheduler_rng(1))
    with pytest.raises(ValueError):
        scheduler.next_agent([])
