"""`common/model_distance.csv`: how far apart the agents' models are at each evaluation."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
from torch import nn

from royalflushlab.algorithms.param_ops import flatten_parameters
from royalflushlab.artifacts.csv_io import write_csv

FIELDNAMES = ["run_id", "checkpoint_id", "num_models", "relative_distance"]


def relative_model_distance(models: Sequence[nn.Module]) -> float:
    """Root mean square distance of the models to their average, divided by the
    norm of that average. 0 means that every model has the same weights.

    Only trained weights count, not batch normalization statistics.
    """
    if not models:
        raise ValueError("At least one model is needed.")
    weights = [flatten_parameters(model) for model in models]
    average = torch.zeros_like(weights[0])
    for vector in weights:
        average += vector / len(weights)
    norm = float(torch.linalg.vector_norm(average))
    if norm == 0.0:
        raise ValueError("The average model has only zero weights.")
    squared = [float(torch.linalg.vector_norm(vector - average)) ** 2 for vector in weights]
    return float((sum(squared) / len(squared)) ** 0.5 / norm)


def write_model_distance_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    write_csv(path, FIELDNAMES, rows)
