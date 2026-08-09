"""Accumulates real wall-clock time spent inside :func:`train_local` calls.

Training happens inside algorithm drivers, not in the run executor, so the
executor cannot itself time "model training" directly. Since one run
executes single-threaded with no concurrency, a simple module-level
accumulator -- installed for the run's duration, read back at the end --
is sufficient without threading a parameter through every algorithm driver.
"""

from __future__ import annotations

_current: list[float] | None = None


def reset() -> None:
    global _current
    _current = [0.0]


def record(duration_seconds: float) -> None:
    if _current is not None:
        _current[0] += duration_seconds


def total() -> float:
    return _current[0] if _current is not None else 0.0
