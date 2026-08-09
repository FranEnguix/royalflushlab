"""`common/confusion_matrices.csv`: sparse per-checkpoint global-test confusion matrices."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from royalflushlab.artifacts.csv_io import json_field, write_csv

FIELDNAMES = [
    "run_id",
    "checkpoint_id",
    "global_round",
    "local_round",
    "consensus_iteration",
    "model_scope",
    "model_owner_id",
    "evaluation_scope",
    "evaluation_agent_id",
    "split",
    "num_samples",
    "class_ids_json",
    "matrix_json",
]


def build_confusion_matrix_row(
    *,
    run_id: str,
    checkpoint_id: str,
    global_round: int | None,
    local_round: int | None,
    consensus_iteration: int | None,
    model_scope: str,
    model_owner_id: str,
    class_ids: list[int],
    matrix: np.ndarray,
) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "checkpoint_id": checkpoint_id,
        "global_round": global_round,
        "local_round": local_round,
        "consensus_iteration": consensus_iteration,
        "model_scope": model_scope,
        "model_owner_id": model_owner_id,
        "evaluation_scope": "global",
        "evaluation_agent_id": None,
        "split": "test",
        "num_samples": int(matrix.sum()),
        "class_ids_json": json_field(class_ids),
        "matrix_json": json_field(matrix.tolist()),
    }


def write_confusion_matrices_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    write_csv(path, FIELDNAMES, rows)
