"""`common/timings.csv`: physical timestamps and durations for every activity."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from royalflushlab.artifacts.csv_io import write_csv

FIELDNAMES = [
    "run_id",
    "record_type",
    "checkpoint_id",
    "evaluation_reason",
    "agent_id",
    "global_round",
    "local_round",
    "consensus_iteration",
    "started_at_utc",
    "finished_at_utc",
    "algorithm_elapsed_seconds",
    "wall_time_seconds",
    "duration_seconds",
    "cumulative_message_count",
    "cumulative_communication_bytes",
    "cumulative_optimizer_steps",
    "cumulative_training_samples",
    "algorithm_energy_joules",
]


def write_timings_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    write_csv(path, FIELDNAMES, rows)
