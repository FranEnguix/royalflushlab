"""`common/data_partition.csv`: class counts for every global or agent split."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from royalflushlab.artifacts.csv_io import write_csv
from royalflushlab.data.partition import AgentSplit

FIELDNAMES = ["run_id", "seed", "partition_scope", "agent_id", "split", "class_id", "num_samples"]


def build_data_partition_rows(
    *,
    run_id: str,
    seed: int,
    agent_splits: list[AgentSplit],
    train_labels: np.ndarray,
    test_labels: np.ndarray,
    class_ids: list[int],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    def add_rows(*, scope: str, agent_id: str, split_name: str, split_labels: np.ndarray) -> None:
        counts = Counter(int(label) for label in split_labels.tolist())
        for class_id in class_ids:
            num_samples = counts.get(class_id, 0)
            if num_samples == 0:
                continue
            rows.append(
                {
                    "run_id": run_id,
                    "seed": seed,
                    "partition_scope": scope,
                    "agent_id": agent_id,
                    "split": split_name,
                    "class_id": class_id,
                    "num_samples": num_samples,
                }
            )

    for split in agent_splits:
        add_rows(
            scope="agent",
            agent_id=split.agent_id,
            split_name="train",
            split_labels=train_labels[split.train_indices],
        )
        add_rows(
            scope="agent",
            agent_id=split.agent_id,
            split_name="validation",
            split_labels=train_labels[split.validation_indices],
        )

    add_rows(scope="global", agent_id="", split_name="test", split_labels=test_labels)
    return rows


def write_data_partition_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    write_csv(path, FIELDNAMES, rows)
