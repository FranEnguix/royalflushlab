"""Trajectory alignment: exact for global-round algorithms, grid-based
latest-observation-at-or-before (no interpolation) for asynchronous ones.
"""

from __future__ import annotations

import statistics
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from royalflushlab.analysis.csv_reader import read_csv
from royalflushlab.artifacts.checkpoints import CHECKPOINT_KIND_BY_BUDGET

DEFAULT_GRID_SIZE = 20

BUDGET_X_FIELD: dict[str, str] = {
    "training_examples": "cumulative_training_samples",
    "algorithm_time_seconds": "algorithm_elapsed_seconds",
    "communication_bytes": "cumulative_communication_bytes",
    "message_count": "cumulative_message_count",
}
"""The ``timings.csv`` column that measures each budget's own resource."""

BUDGET_AXIS_TITLE: dict[str, str] = {
    "training_examples": "Training examples",
    "algorithm_time_seconds": "Algorithm time (s)",
    "communication_bytes": "Cumulative communication bytes",
    "message_count": "Cumulative messages",
}


@dataclass(frozen=True)
class TrajectoryPoint:
    x: float
    n: int
    mean: float
    sd: float | None
    median: float


def _sd(values: list[float]) -> float | None:
    return statistics.stdev(values) if len(values) > 1 else None


def global_round_trajectory(
    run_dirs: list[Path], *, metric_name: str, aggregation: str, split: str = "test"
) -> list[TrajectoryPoint]:
    """Exact alignment by ``global_round`` (design doc: "round-indexed alignment is exact").

    Defaults to the global-test split, since that is the documented
    descriptive curve (design doc, "Global-test descriptive curves");
    ``validation`` and ``test`` rows must never be mixed together.
    """
    by_round: dict[int, list[float]] = defaultdict(list)
    for run_dir in run_dirs:
        df = read_csv(run_dir / "common" / "global_metrics.csv")
        if df.empty:
            continue
        rows = df[
            (df["aggregation"] == aggregation)
            & (df["metric_name"] == metric_name)
            & (df["split"] == split)
            & df["global_round"].notna()
        ]
        for _, row in rows.iterrows():
            by_round[int(row["global_round"])].append(float(row["metric_value"]))

    points = []
    for round_ in sorted(by_round):
        values = by_round[round_]
        points.append(
            TrajectoryPoint(
                x=float(round_),
                n=len(values),
                mean=statistics.mean(values),
                sd=_sd(values),
                median=statistics.median(values),
            )
        )
    return points


def budget_reached_x_values(
    run_dirs: list[Path], *, budget_name: str, x_field: str | None = None
) -> dict[Path, float]:
    """The ``x_field`` value (default: ``BUDGET_X_FIELD[budget_name]``, the
    budget's own resource) at the checkpoint where each run first reached
    ``budget_name`` (``checkpoints/checkpoint_manifest.csv``'s per-budget
    ``checkpoint_kind`` row -- the same source
    :func:`royalflushlab.analysis.aggregate.load_budget_run_summary` reads).

    A run is entirely absent from the returned mapping if it never reached
    this budget (not applicable to its algorithm, or no matching row) --
    callers must treat a missing run as unavailable for this budget, never
    substitute its final/whole-run value.
    """
    resolved_x_field = x_field or BUDGET_X_FIELD[budget_name]
    kind = CHECKPOINT_KIND_BY_BUDGET[budget_name]
    cutoffs: dict[Path, float] = {}
    for run_dir in run_dirs:
        manifest = read_csv(run_dir / "checkpoints" / "checkpoint_manifest.csv")
        if manifest.empty:
            continue
        rows = manifest[manifest["checkpoint_kind"] == kind]
        if rows.empty:
            continue
        checkpoint_id = str(rows.iloc[0]["checkpoint_id"])
        timings = read_csv(run_dir / "common" / "timings.csv")
        matching = timings[timings["checkpoint_id"] == checkpoint_id]
        if matching.empty:
            continue
        cutoffs[run_dir] = float(matching.iloc[0][resolved_x_field])
    return cutoffs


def round_duration_trajectory(run_dirs: list[Path], *, round_kind: str) -> list[TrajectoryPoint]:
    """Real elapsed time (``algorithm_elapsed_seconds``) spent completing
    each round, aligned by round index.

    ``round_kind`` is ``"global_round"`` (one round shared by every agent,
    e.g. ``col``/``fedavg``) or ``"local_round"`` (an asynchronous
    algorithm's own per-agent round, e.g. ``acol`` and every coalition
    variant) -- the ``timings.csv`` ``record_type``/round-column pair that
    matches :attr:`royalflushlab.registries.algorithms.AlgorithmInfo.round_kind`
    with ``"_round"`` appended. "Round" is a different unit of work
    depending on the algorithm family, so this is a per-algorithm
    cost-of-its-own-round comparison across the run, not a claim that round
    N is the same amount of work across different algorithms.

    For ``"local_round"``, each agent's round counter advances
    independently, so a duration is the elapsed-time delta between that
    *same agent's* consecutive round completions; different agents' round
    N are pooled together at the same ``x=N`` (``n`` therefore counts
    ``(run, agent)`` round instances observed at that index, not just
    contributing runs).
    """
    round_column = "global_round" if round_kind == "global_round" else "local_round"
    grouped: dict[int, list[float]] = defaultdict(list)
    for run_dir in run_dirs:
        timings = read_csv(run_dir / "common" / "timings.csv")
        if timings.empty:
            continue
        rows = timings[timings["record_type"] == round_kind]
        if rows.empty:
            continue
        groups = [(None, rows)] if round_kind == "global_round" else list(rows.groupby("agent_id"))
        for _, group in groups:
            group_sorted = group.sort_values(round_column, kind="stable")
            previous_elapsed = 0.0
            for _, row in group_sorted.iterrows():
                round_index = int(row[round_column])
                elapsed = float(row["algorithm_elapsed_seconds"])
                grouped[round_index].append(elapsed - previous_elapsed)
                previous_elapsed = elapsed

    points: list[TrajectoryPoint] = []
    for round_index in sorted(grouped):
        durations = grouped[round_index]
        points.append(
            TrajectoryPoint(
                x=float(round_index),
                n=len(durations),
                mean=statistics.mean(durations),
                sd=_sd(durations),
                median=statistics.median(durations),
            )
        )
    return points


def _run_series(
    run_dir: Path, *, metric_name: str, aggregation: str, x_field: str, split: str
) -> pd.DataFrame:
    metrics = read_csv(run_dir / "common" / "global_metrics.csv")
    if metrics.empty:
        return pd.DataFrame(columns=["checkpoint_id", "metric_value", x_field])
    rows = metrics[
        (metrics["aggregation"] == aggregation)
        & (metrics["metric_name"] == metric_name)
        & (metrics["split"] == split)
    ]

    timings = read_csv(run_dir / "common" / "timings.csv")
    if timings.empty:
        return pd.DataFrame(columns=["checkpoint_id", "metric_value", x_field])
    evaluations = timings[timings["record_type"] == "evaluation"][["checkpoint_id", x_field]]

    merged = rows.merge(evaluations, on="checkpoint_id", how="inner")
    # Stable sort: two evaluations can legitimately tie on x_field (e.g. no
    # communication happened between them), and ties must keep the merge's
    # original chronological order so "latest observation at or before" below
    # resolves to the temporally later one, not an arbitrary one.
    return merged.sort_values(x_field, kind="stable")


def async_trajectory(
    run_dirs: list[Path],
    *,
    metric_name: str,
    aggregation: str,
    x_field: str,
    grid_size: int = DEFAULT_GRID_SIZE,
    split: str = "test",
    cutoff_by_run: dict[Path, float] | None = None,
) -> list[TrajectoryPoint]:
    """Grid alignment using the latest observation at or before each grid point,
    without interpolation (design doc, "Asynchronous evaluations... define a
    common grid... selects the latest observed evaluation at or before each
    grid coordinate without interpolation"). Defaults to the global-test split
    (validation and test rows must never be mixed together).

    A run's own observed range ends at its last recorded ``x_field`` value;
    grid coordinates beyond that are outside what the run ever measured, so
    the run does not contribute there (design doc: "later points can have
    fewer contributing runs"). Without this cutoff, a shorter run's final
    value would otherwise be forward-filled indefinitely across every later
    grid point, silently inflating ``n`` and blending a stale observation
    into runs that are still genuinely progressing.

    ``cutoff_by_run`` (e.g. from :func:`budget_reached_x_values`) additionally
    restricts each run to its data at or before a *specific* x value (for a
    fair per-budget comparison: only the data from the beginning of the
    experiment until that run's own budget-reached point). A run entirely
    absent from ``cutoff_by_run`` is excluded outright -- it never reached
    the budget this trajectory is being scoped to, so it must not
    contribute its whole-run data instead.
    """
    if cutoff_by_run is not None:
        run_dirs = [run_dir for run_dir in run_dirs if run_dir in cutoff_by_run]
    series_by_run = [
        _run_series(
            run_dir, metric_name=metric_name, aggregation=aggregation, x_field=x_field, split=split
        )
        for run_dir in run_dirs
    ]
    if cutoff_by_run is not None:
        series_by_run = [
            series[series[x_field] <= cutoff_by_run[run_dir]]
            for series, run_dir in zip(series_by_run, run_dirs, strict=True)
        ]
    all_x = [float(v) for series in series_by_run for v in series[x_field].tolist()]
    if not all_x:
        return []

    grid = np.linspace(min(all_x), max(all_x), grid_size)
    points: list[TrajectoryPoint] = []
    for grid_x in grid:
        values: list[float] = []
        for series in series_by_run:
            if series.empty:
                continue
            run_max_x = float(series[x_field].max())
            if grid_x > run_max_x:
                continue  # beyond this run's own observed range: unavailable, not forward-filled
            candidates = series[series[x_field] <= grid_x]
            if not candidates.empty:
                values.append(float(candidates.iloc[-1]["metric_value"]))
        if values:
            points.append(
                TrajectoryPoint(
                    x=float(grid_x),
                    n=len(values),
                    mean=statistics.mean(values),
                    sd=_sd(values),
                    median=statistics.median(values),
                )
            )
    return points
