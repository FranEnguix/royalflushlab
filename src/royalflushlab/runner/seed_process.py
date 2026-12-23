"""Runs one seed in its own operating-system process.

Memory held by a finished run is not all returned to the system, and the first
run in a process pays one-time startup costs. Seeds that share a process are
therefore not independent measurements of memory or CPU time.
"""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, wait
from multiprocessing import get_context

INTERRUPT_GRACE_SECONDS = 10.0
"""How long an interrupted run may take to write its partial artifacts."""


def run_in_new_process[**P, T](function: Callable[P, T], /, *args: P.args, **kwargs: P.kwargs) -> T:
    """Call ``function`` in a new process and return its result.

    An exception raised by the child is raised here with the child's traceback
    attached. A child that dies without one (e.g. killed for using too much
    memory) raises ``BrokenProcessPool``. The process is spawned rather than
    forked, because CUDA cannot be used in a forked process.
    """
    executor = ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn"))
    try:
        future = executor.submit(function, *args, **kwargs)
        try:
            result = future.result()
        except KeyboardInterrupt:
            # Ctrl+C reaches the child too: let it save its partial artifacts.
            wait([future], timeout=INTERRUPT_GRACE_SECONDS)
            raise
    except KeyboardInterrupt:
        executor.terminate_workers()  # type: ignore[attr-defined]  # new in Python 3.14
        raise
    except BaseException:
        executor.shutdown()
        raise
    executor.shutdown()
    return result
