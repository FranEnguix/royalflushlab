"""`common/global_metrics.csv`: experiment-level aggregate metrics at each checkpoint."""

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
    "evaluation_scope",
    "split",
    "aggregation",
    "metric_name",
    "metric_value",
    "num_samples",
    "source_agent_id",
]


def build_single_model_global_rows(
    *,
    run_id: str,
    checkpoint_id: str,
    evaluated_at_utc: str,
    global_round: int | None,
    split: str,
    aggregation: str,
    metrics: dict[str, float],
    num_samples: int,
) -> list[dict[str, Any]]:
    """One row per metric for a single-model owner (``centralized`` or ``server``)."""
    return [
        {
            "run_id": run_id,
            "checkpoint_id": checkpoint_id,
            "evaluated_at_utc": evaluated_at_utc,
            "global_round": global_round,
            "evaluation_scope": "global",
            "split": split,
            "aggregation": aggregation,
            "metric_name": metric_name,
            "metric_value": metrics[metric_name],
            "num_samples": num_samples,
            "source_agent_id": None,
        }
        for metric_name in METRIC_NAMES
    ]


def build_agent_aggregate_global_rows(
    *,
    run_id: str,
    checkpoint_id: str,
    evaluated_at_utc: str,
    global_round: int | None,
    split: str,
    per_agent_metrics: dict[str, dict[str, float]],
    per_agent_num_samples: dict[str, int],
) -> list[dict[str, Any]]:
    """``agent_mean``/``agent_weighted_mean``/``agent_min``/``agent_max`` rows."""
    rows: list[dict[str, Any]] = []
    agent_ids = sorted(per_agent_metrics, key=lambda a: int(a[1:]))
    total_samples = sum(per_agent_num_samples.values())
    for metric_name in METRIC_NAMES:
        values = {agent_id: per_agent_metrics[agent_id][metric_name] for agent_id in agent_ids}
        mean_value = sum(values.values()) / len(values)
        weighted_value = (
            sum(values[a] * per_agent_num_samples[a] for a in agent_ids) / total_samples
            if total_samples > 0
            else mean_value
        )
        min_agent = min(agent_ids, key=lambda a: values[a])
        max_agent = max(agent_ids, key=lambda a: values[a])

        def _row(
            aggregation: str,
            value: float,
            source_agent_id: str | None,
            *,
            metric_name: str = metric_name,
        ) -> dict[str, Any]:
            return {
                "run_id": run_id,
                "checkpoint_id": checkpoint_id,
                "evaluated_at_utc": evaluated_at_utc,
                "global_round": global_round,
                "evaluation_scope": "global",
                "split": split,
                "aggregation": aggregation,
                "metric_name": metric_name,
                "metric_value": value,
                "num_samples": total_samples,
                "source_agent_id": source_agent_id,
            }

        rows.append(_row("agent_mean", mean_value, None))
        rows.append(_row("agent_weighted_mean", weighted_value, None))
        rows.append(_row("agent_min", values[min_agent], min_agent))
        rows.append(_row("agent_max", values[max_agent], max_agent))
    return rows


def write_global_metrics_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    write_csv(path, FIELDNAMES, rows)
