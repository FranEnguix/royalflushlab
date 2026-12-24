from __future__ import annotations

import pytest

from royalflushlab.budgets.clock import PausableClock
from royalflushlab.budgets.controller import BudgetController
from royalflushlab.config.schemas.budgets import BudgetsConfig


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def _targets(**overrides: float) -> BudgetsConfig:
    base = {
        "training_examples": 10,
        "algorithm_time_seconds": 5.0,
        "communication_bytes": 100,
        "message_count": 4,
    }
    base.update(overrides)
    return BudgetsConfig(**base)  # type: ignore[arg-type]


def _controller(
    applicable: tuple[str, ...], fake: FakeClock, **target_overrides: float
) -> BudgetController:
    clock = PausableClock(time_fn=fake)
    clock.start()
    return BudgetController(
        targets=_targets(**target_overrides), applicable_budgets=applicable, clock=clock
    )


def test_local_centralized_applicability_ignores_communication_budgets() -> None:
    fake = FakeClock()
    controller = _controller(("training_examples", "algorithm_time_seconds"), fake)
    controller.record_communication(num_bytes=10_000, num_messages=100)  # should never matter
    controller.record_training_examples(10)
    crossed = controller.complete_action()
    assert crossed == {"training_examples"}
    assert "communication_bytes" not in controller.applicable_budgets
    assert "message_count" not in controller.applicable_budgets


def test_communicating_algorithm_uses_all_four_budgets() -> None:
    fake = FakeClock()
    controller = _controller(
        ("training_examples", "algorithm_time_seconds", "communication_bytes", "message_count"),
        fake,
    )
    assert controller.applicable_budgets == {
        "training_examples",
        "algorithm_time_seconds",
        "communication_bytes",
        "message_count",
    }


def test_atomic_action_can_cross_multiple_targets_together() -> None:
    fake = FakeClock()
    controller = _controller(
        ("training_examples", "algorithm_time_seconds", "communication_bytes", "message_count"),
        fake,
        training_examples=5,
        communication_bytes=50,
        message_count=2,
        algorithm_time_seconds=1.0,
    )
    controller.record_training_examples(5)
    controller.record_communication(num_bytes=50, num_messages=2)
    fake.advance(2.0)
    crossed = controller.complete_action()
    assert crossed == {
        "training_examples",
        "algorithm_time_seconds",
        "communication_bytes",
        "message_count",
    }
    assert controller.all_required_crossed()


def test_target_not_reported_twice() -> None:
    fake = FakeClock()
    controller = _controller(("training_examples",), fake, training_examples=5)
    controller.record_training_examples(5)
    first = controller.complete_action()
    assert first == {"training_examples"}
    controller.record_training_examples(1)
    second = controller.complete_action()
    assert second == set()  # already reported; not re-crossed


def test_overshoot_is_recorded_but_still_counts_as_crossed() -> None:
    fake = FakeClock()
    controller = _controller(("training_examples",), fake, training_examples=5)
    controller.record_training_examples(100)  # atomic action overshoots the target
    crossed = controller.complete_action()
    assert crossed == {"training_examples"}
    assert controller.counters.training_examples == 100


def test_success_requires_every_applicable_budget() -> None:
    fake = FakeClock()
    controller = _controller(
        ("training_examples", "message_count"), fake, training_examples=1, message_count=1
    )
    controller.record_training_examples(1)
    controller.complete_action()
    assert not controller.all_required_crossed()
    controller.record_communication(num_bytes=0, num_messages=1)
    controller.complete_action()
    assert controller.all_required_crossed()


def test_algorithm_time_budget_crossed_via_clock_advance_alone() -> None:
    fake = FakeClock()
    controller = _controller(("algorithm_time_seconds",), fake, algorithm_time_seconds=3.0)
    fake.advance(3.0)
    crossed = controller.complete_action()
    assert crossed == {"algorithm_time_seconds"}


def test_unknown_applicable_budget_name_rejected() -> None:
    clock = PausableClock(time_fn=FakeClock())
    clock.start()
    with pytest.raises(ValueError):
        BudgetController(targets=_targets(), applicable_budgets=("not_a_budget",), clock=clock)


def test_a_run_may_end_without_a_budget_that_is_not_required() -> None:
    fake = FakeClock()
    clock = PausableClock(time_fn=fake)
    clock.start()
    controller = BudgetController(
        targets=_targets(),
        applicable_budgets=("training_examples", "communication_bytes"),
        required_budgets=("training_examples",),
        clock=clock,
    )
    controller.record_training_examples(10)
    assert controller.complete_action() == {"training_examples"}
    assert controller.all_required_crossed()
    assert "communication_bytes" not in controller.crossed_budgets


def test_required_budgets_must_be_applicable() -> None:
    with pytest.raises(ValueError, match="required_budgets"):
        BudgetController(
            targets=_targets(),
            applicable_budgets=("training_examples",),
            required_budgets=("message_count",),
            clock=PausableClock(time_fn=FakeClock()),
        )
