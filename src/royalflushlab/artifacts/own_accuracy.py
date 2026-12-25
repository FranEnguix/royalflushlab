"""`common/own_accuracy.csv`: test accuracy on data like each agent's own, at each evaluation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from royalflushlab.artifacts.csv_io import write_csv
from royalflushlab.data.partition import AgentSplit

FIELDNAMES = ["run_id", "checkpoint_id", "model_owner_id", "agent_id", "own_accuracy"]


def label_shares(
    agent_splits: list[AgentSplit], train_labels: np.ndarray, class_ids: list[int]
) -> dict[str, np.ndarray]:
    """The share of each class in every agent's training data."""
    return {
        split.agent_id: np.array(
            [
                float(np.mean(train_labels[split.train_indices] == class_id))
                for class_id in class_ids
            ]
        )
        for split in agent_splits
    }


def own_accuracy(confusion_matrix: np.ndarray, shares: np.ndarray) -> float:
    """The accuracy expected on test data with the label shares of one agent.

    It weights the accuracy on each class by the share of that class. Classes
    without test examples are left out, and the other shares are rescaled.
    """
    examples = confusion_matrix.sum(axis=1)
    tested = examples > 0
    covered = float(shares[tested].sum())
    if covered == 0.0:
        raise ValueError("The test set has no example of the agent's classes.")
    recall = np.diag(confusion_matrix)[tested] / examples[tested]
    return float(recall @ shares[tested]) / covered


def build_own_accuracy_rows(
    *,
    run_id: str,
    checkpoint_id: str,
    model_owner_id: str,
    confusion_matrix: np.ndarray,
    shares_by_agent: dict[str, np.ndarray],
) -> list[dict[str, Any]]:
    """One row for an agent's model, or one per agent for a model they all share."""
    agent_ids = [model_owner_id] if model_owner_id in shares_by_agent else list(shares_by_agent)
    return [
        {
            "run_id": run_id,
            "checkpoint_id": checkpoint_id,
            "model_owner_id": model_owner_id,
            "agent_id": agent_id,
            "own_accuracy": own_accuracy(confusion_matrix, shares_by_agent[agent_id]),
        }
        for agent_id in agent_ids
    ]


def write_own_accuracy_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    write_csv(path, FIELDNAMES, rows)
