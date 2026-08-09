from __future__ import annotations

import pytest

from royalflushlab.budgets.clock import PausableClock, WallClock


class FakeClock:
    """A fake monotonic time source advanced explicitly by tests."""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def test_pausable_clock_accumulates_only_while_running() -> None:
    fake = FakeClock()
    clock = PausableClock(time_fn=fake)
    clock.start()
    fake.advance(5.0)
    assert clock.elapsed() == pytest.approx(5.0)
    clock.pause()
    fake.advance(100.0)  # instrumentation time: must not count
    assert clock.elapsed() == pytest.approx(5.0)
    clock.resume()
    fake.advance(2.0)
    assert clock.elapsed() == pytest.approx(7.0)


def test_pausable_clock_paused_context_manager() -> None:
    fake = FakeClock()
    clock = PausableClock(time_fn=fake)
    clock.start()
    fake.advance(1.0)
    with clock.paused():
        fake.advance(50.0)
    fake.advance(1.0)
    assert clock.elapsed() == pytest.approx(2.0)


def test_pausable_clock_double_start_raises() -> None:
    fake = FakeClock()
    clock = PausableClock(time_fn=fake)
    clock.start()
    with pytest.raises(RuntimeError):
        clock.start()


def test_pausable_clock_pause_without_running_raises() -> None:
    fake = FakeClock()
    clock = PausableClock(time_fn=fake)
    with pytest.raises(RuntimeError):
        clock.pause()


def test_pausable_clock_double_pause_raises() -> None:
    fake = FakeClock()
    clock = PausableClock(time_fn=fake)
    clock.start()
    clock.pause()
    with pytest.raises(RuntimeError):
        clock.pause()


def test_wall_clock_never_pauses_and_measures_from_construction() -> None:
    fake = FakeClock()
    wall = WallClock(time_fn=fake)
    fake.advance(3.0)
    assert wall.elapsed() == pytest.approx(3.0)
    fake.advance(4.0)
    assert wall.elapsed() == pytest.approx(7.0)


def test_wall_clock_and_algorithm_clock_diverge_during_instrumentation() -> None:
    fake = FakeClock()
    wall = WallClock(time_fn=fake)
    algo = PausableClock(time_fn=fake)
    algo.start()
    fake.advance(2.0)
    with algo.paused():
        fake.advance(10.0)  # instrumentation: wall time grows, algorithm time does not
    assert wall.elapsed() == pytest.approx(12.0)
    assert algo.elapsed() == pytest.approx(2.0)
