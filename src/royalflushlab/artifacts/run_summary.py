"""`common/run_summary.csv`: one-row summary of a successful run."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from royalflushlab.artifacts.csv_io import write_csv

FIELDNAMES = [
    "run_id",
    "seed",
    "started_at_utc",
    "finished_at_utc",
    "wall_time_seconds",
    "algorithm_time_seconds",
    "instrumentation_time_seconds",
    "training_time_seconds",
    "device",
]


def write_run_summary_csv(path: Path, row: dict[str, Any]) -> None:
    write_csv(path, FIELDNAMES, [row])
