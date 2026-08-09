"""`common/agent_metrics.csv`: per-model-owner scalar metrics at each checkpoint."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from royalflushlab.artifacts.csv_io import write_csv
from royalflushlab.evaluation.metrics import METRIC_NAMES

FIELDNAMES = [
    "run_id",
    "checkpoint_id",
    "evaluated_at_utc",
    "global_round",
    "local_round",
    "consensus_iteration",
    "agent_id",
    "evaluation_scope",
    "evaluation_agent_id",
    "split",
    "metric_name",
    "metric_value",
    "num_samples",
]


def build_agent_metric_rows(
    *,
    run_id: str,
    checkpoint_id: str,
    evaluated_at_utc: str,
    global_round: int | None,
    local_round: int | None,
    consensus_iteration: int | None,
    owner_id: str,
    split: str,
    metrics: dict[str, float],
    num_samples: int,
    evaluation_scope: str,
    evaluation_agent_id: str | None,
) -> list[dict[str, Any]]:
    return [
        {
            "run_id": run_id,
            "checkpoint_id": checkpoint_id,
            "evaluated_at_utc": evaluated_at_utc,
            "global_round": global_round,
            "local_round": local_round,
            "consensus_iteration": consensus_iteration,
            "agent_id": owner_id,
            "evaluation_scope": evaluation_scope,
            "evaluation_agent_id": evaluation_agent_id,
            "split": split,
            "metric_name": metric_name,
            "metric_value": metrics[metric_name],
            "num_samples": num_samples,
        }
        for metric_name in METRIC_NAMES
    ]


def write_agent_metrics_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    write_csv(path, FIELDNAMES, rows)
