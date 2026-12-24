"""Test scores at fixed shares of the training budget, read from one finished run."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from royalflushlab.analysis.csv_reader import read_csv
from royalflushlab.analysis.trajectories import BUDGET_X_FIELD
from royalflushlab.artifacts.checkpoints import CHECKPOINT_KIND_BY_BUDGET
from royalflushlab.registries.algorithms import aggregation_kind_for_algorithm

PROGRESS_BUDGET = "training_examples"
PROGRESS_FRACTIONS: tuple[float, ...] = (0.25, 0.5, 1.0)
MAX_GAP = 0.05
"""A share is left out when no evaluation is this close to it, as a part of the budget."""


def _scores_at(metrics: pd.DataFrame, checkpoint_id: str, aggregation: str) -> dict[str, float]:
    rows = metrics[(metrics["checkpoint_id"] == checkpoint_id) & (metrics["split"] == "test")]

    def value(kind: str) -> float | None:
        found = rows[(rows["aggregation"] == kind) & (rows["metric_name"] == "f1_macro")]
        return None if found.empty else float(found.iloc[0]["metric_value"])

    # Every agent of a server or centralized algorithm uses the same model.
    worst = "agent_min" if aggregation == "agent_mean" else aggregation
    scores = {"f1_macro": value(aggregation), "worst_agent_f1_macro": value(worst)}
    return {name: score for name, score in scores.items() if score is not None}


def scores_by_progress(run_dir: Path, *, algorithm_name: str) -> dict[float, dict[str, float]]:
    """Share of the training budget -> metric -> value.

    The full budget is the checkpoint where it was reached. Every other share
    uses the evaluation nearest to it, and is left out if none is close.
    """
    manifest = read_csv(run_dir / "checkpoints" / "checkpoint_manifest.csv")
    reached = manifest[manifest["checkpoint_kind"] == CHECKPOINT_KIND_BY_BUDGET[PROGRESS_BUDGET]]
    if reached.empty:
        return {}
    budget = float(reached.iloc[0]["checkpoint_target"])
    timings = read_csv(run_dir / "common" / "timings.csv")
    evaluations = timings[timings["record_type"] == "evaluation"]
    trained = evaluations[BUDGET_X_FIELD[PROGRESS_BUDGET]].astype(float)
    metrics = read_csv(run_dir / "common" / "global_metrics.csv")
    aggregation = aggregation_kind_for_algorithm(algorithm_name)

    result: dict[float, dict[str, float]] = {}
    for fraction in PROGRESS_FRACTIONS:
        if fraction == 1.0:
            checkpoint_id = str(reached.iloc[0]["checkpoint_id"])
        else:
            gaps = (trained - fraction * budget).abs()
            if gaps.min() > MAX_GAP * budget:
                continue
            checkpoint_id = str(evaluations.loc[gaps.idxmin(), "checkpoint_id"])
        result[fraction] = _scores_at(metrics, checkpoint_id, aggregation)
    return result
