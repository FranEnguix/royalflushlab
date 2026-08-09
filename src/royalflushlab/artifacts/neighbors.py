"""`common/neighbors.csv`: active neighbour-set snapshots for topology-based runs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import networkx as nx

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
    "neighbors_json",
]


def build_initial_neighbor_rows(
    *, run_id: str, graph: nx.Graph, timestamp: str
) -> list[dict[str, Any]]:
    rows = []
    for agent_id in sorted(graph.nodes, key=lambda a: int(a[1:])):
        neighbors = sorted(graph.neighbors(agent_id), key=lambda a: int(a[1:]))
        rows.append(
            {
                "run_id": run_id,
                "agent_id": agent_id,
                "global_round": None,
                "local_round": None,
                "consensus_iteration": 0,
                "updated_at_utc": timestamp,
                "algorithm_elapsed_seconds": 0.0,
                "wall_time_seconds": 0.0,
                "change_type": "initial",
                "neighbors_json": json_field(neighbors),
            }
        )
    return rows


def write_neighbors_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    write_csv(path, FIELDNAMES, rows)
