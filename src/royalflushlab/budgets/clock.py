"""Pausable algorithm clock and continuous true wall clock.

Both clocks accept an injectable ``time_fn`` so tests can use fake,
deterministic clocks instead of sleeping (design doc: "Tests must use fake
clocks, tiny deterministic actions, and no sleeping").
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from time import monotonic


class PausableClock:
    """A monotonic clock that can be paused for instrumentation work.

    Instrumentation (metric evaluation, confusion-matrix computation, CSV
    writes, model serialization) pauses this clock; it therefore measures
    only the ``algorithm_time_seconds`` budget, per the design doc.
    """

    def __init__(self, time_fn: Callable[[], float] = monotonic) -> None:
        self._time_fn = time_fn
        self._accumulated: float = 0.0
        self._segment_start: float | None = None

    def start(self) -> None:
        if self._segment_start is not None:
            raise RuntimeError("PausableClock.start() called while already running.")
        self._segment_start = self._time_fn()

    def pause(self) -> None:
        if self._segment_start is None:
            raise RuntimeError("PausableClock.pause() called while not running.")
        self._accumulated += self._time_fn() - self._segment_start
        self._segment_start = None

    def resume(self) -> None:
        if self._segment_start is not None:
            raise RuntimeError("PausableClock.resume() called while already running.")
        self._segment_start = self._time_fn()

    def elapsed(self) -> float:
        if self._segment_start is None:
            return self._accumulated
        return self._accumulated + (self._time_fn() - self._segment_start)

    @contextmanager
    def paused(self) -> Iterator[None]:
        """Pause for the duration of one instrumentation action, then resume."""
        self.pause()
        try:
            yield
        finally:
            self.resume()


class WallClock:
    """A continuously running clock that is never paused.

    Measures true end-to-end wall time, including instrumentation overhead,
    resource use, energy, and emissions.
    """

    def __init__(self, time_fn: Callable[[], float] = monotonic) -> None:
        self._time_fn = time_fn
        self._start = time_fn()

    def elapsed(self) -> float:
        return self._time_fn() - self._start
