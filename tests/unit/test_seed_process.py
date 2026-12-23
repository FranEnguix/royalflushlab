from __future__ import annotations

import os
import signal
import threading
import time
import traceback
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

import psutil
import pytest

from royalflushlab.runner import seed_process
from royalflushlab.runner.seed_process import run_in_new_process
from tests.unit import runner_process_functions as functions


def test_every_call_gets_its_own_process() -> None:
    first = run_in_new_process(functions.process_id)
    second = run_in_new_process(functions.process_id)
    assert len({os.getpid(), first, second}) == 3


def test_child_errors_keep_their_type_and_traceback() -> None:
    with pytest.raises(ValueError, match="child failure") as error:
        run_in_new_process(functions.fail)
    assert "in fail" in "".join(traceback.format_exception(error.value))


def test_child_interrupt_reaches_the_caller() -> None:
    with pytest.raises(KeyboardInterrupt):
        run_in_new_process(functions.interrupt)


def test_child_crash_is_an_error_not_a_hang() -> None:
    with pytest.raises(BrokenProcessPool):
        run_in_new_process(functions.crash)


def test_interrupting_the_caller_stops_the_child(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    monkeypatch.setattr(seed_process, "INTERRUPT_GRACE_SECONDS", 0.1)
    started = tmp_path / "started"

    def interrupt_once_started() -> None:
        while not (started.exists() and started.read_text(encoding="utf-8")):
            time.sleep(0.02)
        main_thread_id = threading.main_thread().ident
        assert main_thread_id is not None
        signal.pthread_kill(main_thread_id, signal.SIGINT)

    # A shell starts background jobs with SIGINT ignored; restore the default.
    previous_handler = signal.signal(signal.SIGINT, signal.default_int_handler)
    request.addfinalizer(lambda: signal.signal(signal.SIGINT, previous_handler))
    threading.Thread(target=interrupt_once_started, daemon=True).start()
    with pytest.raises(KeyboardInterrupt):
        run_in_new_process(functions.signal_start_then_sleep, started, 20.0)

    child_pid = int(started.read_text(encoding="utf-8"))
    deadline = time.monotonic() + 5
    while psutil.pid_exists(child_pid) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not psutil.pid_exists(child_pid)
