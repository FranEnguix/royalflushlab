"""`coalition/coalitions.csv`: intra/out-of-coalition snapshots for coalition algorithms."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from royalflushlab.artifacts.csv_io import json_field, write_csv

FIELDNAMES = [
    "run_id",
    "agent_id",
    "global_round",
    "local_round",
    "consensus_iteration",
    "updated_at_utc",
    "algorithm_elapsed_seconds",
    "wall_time_seconds",
    "change_type",
    "selection_rule",
    "selection_parameter",
    "intra_coalition_agents_json",
    "out_coalition_agents_json",
]


def coalition_change_type(
    *,
    previous: tuple[list[str], list[str]] | None,
    intra: list[str],
    out: list[str],
) -> str | None:
    """``None`` means neither side changed, so no row should be written."""
    if previous is None:
        return "initial"
    intra_changed = set(previous[0]) != set(intra)
    out_changed = set(previous[1]) != set(out)
    if intra_changed and out_changed:
        return "both_changed"
    if intra_changed:
        return "intra_changed"
    if out_changed:
        return "out_changed"
    return None


def build_coalition_row(
    *,
    run_id: str,
    agent_id: str,
    local_round: int,
    consensus_iteration: int | None,
    updated_at_utc: str,
    algorithm_elapsed_seconds: float,
    wall_time_seconds: float,
    change_type: str,
    selection_rule: str,
    selection_parameter: float | None,
    intra: list[str],
    out: list[str],
) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "agent_id": agent_id,
        "global_round": None,
        "local_round": local_round,
        "consensus_iteration": consensus_iteration,
        "updated_at_utc": updated_at_utc,
        "algorithm_elapsed_seconds": algorithm_elapsed_seconds,
        "wall_time_seconds": wall_time_seconds,
        "change_type": change_type,
        "selection_rule": selection_rule,
        "selection_parameter": selection_parameter,
        "intra_coalition_agents_json": json_field(sorted(intra, key=lambda a: int(a[1:]))),
        "out_coalition_agents_json": json_field(sorted(out, key=lambda a: int(a[1:]))),
    }


def write_coalitions_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    write_csv(path, FIELDNAMES, rows)
