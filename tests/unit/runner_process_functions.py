"""Functions a spawned child process can import by name."""

from __future__ import annotations

import os
import time
from pathlib import Path


def process_id() -> int:
    return os.getpid()


def fail() -> None:
    raise ValueError("child failure")


def interrupt() -> None:
    raise KeyboardInterrupt


def crash() -> None:
    os._exit(3)


def signal_start_then_sleep(started: Path, seconds: float) -> None:
    started.write_text(str(os.getpid()), encoding="utf-8")
    time.sleep(seconds)
