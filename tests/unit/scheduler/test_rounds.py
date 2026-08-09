from __future__ import annotations

from royalflushlab.scheduler.rounds import RoundTracker


def test_global_round_advances_from_zero() -> None:
    tracker = RoundTracker()
    assert tracker.global_round == 0
    assert tracker.advance_global_round() == 1
    assert tracker.advance_global_round() == 2


def test_local_rounds_are_independent_per_agent() -> None:
    tracker = RoundTracker()
    assert tracker.advance_local_round("a1") == 1
    assert tracker.advance_local_round("a1") == 2
    assert tracker.advance_local_round("a2") == 1
    assert tracker.local_round("a1") == 2
    assert tracker.local_round("a2") == 1
    assert tracker.local_round("a3") == 0
