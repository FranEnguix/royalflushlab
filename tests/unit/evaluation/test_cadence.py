from __future__ import annotations

import pytest

from royalflushlab.evaluation.cadence import RoundCadence


def test_is_due_once_per_round_of_training() -> None:
    cadence = RoundCadence(examples_per_round=100)
    # Ten agents with 10 examples each, one local training at a time.
    due = [cadence.is_due(examples) for examples in range(10, 310, 10)]
    assert [10 * (i + 1) for i, value in enumerate(due) if value] == [100, 200, 300]


def test_overshooting_a_round_does_not_delay_the_next_one() -> None:
    cadence = RoundCadence(examples_per_round=100)
    assert cadence.is_due(130)
    assert not cadence.is_due(190)
    assert cadence.is_due(205)


def test_skipped_rounds_count_as_one_evaluation() -> None:
    cadence = RoundCadence(examples_per_round=100)
    assert cadence.is_due(350)
    assert not cadence.is_due(399)
    assert cadence.is_due(400)


def test_rejects_an_empty_round() -> None:
    with pytest.raises(ValueError, match="positive"):
        RoundCadence(examples_per_round=0)
