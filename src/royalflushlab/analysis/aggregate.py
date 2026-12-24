"""Run-level aggregation: reduces one run's artifact CSVs to the scalar
values every required table/plot needs.

:func:`load_run_summary` reads the ``"last"`` checkpoint (the documented
stopping-rule state); it is retained only because ``"last"`` is still
written for run-completion bookkeeping (see
:mod:`royalflushlab.artifacts.checkpoints`), never for a cross-algorithm
comparison. Every comparison table/plot instead uses
:func:`load_budget_run_summary`, anchored to the checkpoint where a
specific budget was first reached -- different algorithms reach ``"last"``
(every applicable budget crossed) after wildly different total resource
consumption, which makes it an unfair basis for comparison.
"""

from __future__ import annotations

import json
import statistics
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from royalflushlab.algorithms.base import CONTROL_PAYLOAD_TYPES
from royalflushlab.analysis.csv_reader import read_csv
from royalflushlab.analysis.run_energy import RunEnergy, read_run_energy
from royalflushlab.analysis.trajectories import BUDGET_X_FIELD
from royalflushlab.artifacts.checkpoints import CHECKPOINT_KIND_BY_BUDGET
from royalflushlab.evaluation.metrics import POOLED_VALIDATION_SPLIT
from royalflushlab.registries.algorithms import aggregation_kind_for_algorithm


@dataclass(frozen=True)
class RunSummary:
    seed: int
    checkpoint_id: str
    aggregation: str
    test_metrics: dict[str, float]
    validation_metrics: dict[str, float]
    agent_test_f1_macro: dict[str, float]
    worst_agent: str | None
    best_agent: str | None
    final_message_count: float | None
    final_communication_bytes: float | None
    model_bytes: float
    control_bytes: float
    wall_time_seconds: float | None
    algorithm_time_seconds: float | None
    instrumentation_time_seconds: float | None
    training_time_seconds: float | None
    max_process_rss_bytes: float | None
    max_gpu_memory_allocated_bytes: float | None
    max_gpu_memory_reserved_bytes: float | None
    energy_joules: float | None = None
    """The algorithm's own energy, without evaluation or other measuring."""
    energy_source: str | None = None
    """How energy was obtained; values from different sources are not comparable."""
    emissions_mg: float | None = None
    carbon_intensity_g_per_kwh: float | None = None
    coalition_sizes: dict[str, list[tuple[int, int]]] = field(default_factory=dict)
    """agent_id -> list of (intra_size, out_size) snapshots, coalition algorithms only."""
    pooled_validation_metrics: dict[str, float] = field(default_factory=dict)
    """Agent-owned models only; empty for results recorded without it."""
    test_metrics_interval_mean: dict[str, float] = field(default_factory=dict)
    """Mean of every evaluation up to the budget, a measure of learning speed.
    Every other metric field is the score at ``checkpoint_id`` itself."""
    model_distance: float | None = None
    """How far the agents' models are from their average, relative to its norm.
    ``None`` for a single model, and for results recorded without it."""

    @property
    def agent_measures(self) -> dict[str, float]:
        """Differences between agents at ``checkpoint_id``. With one server or
        centralized model, every agent gets that model's score, and there is no
        spread to report."""
        if self.aggregation != "agent_mean":
            score = self.test_metrics.get("f1_macro")
            return {} if score is None else {"worst_agent_f1_macro": score}
        scores = list(self.agent_test_f1_macro.values())
        measures = {"worst_agent_f1_macro": min(scores)} if scores else {}
        if len(scores) > 1:
            measures["agent_f1_macro_sd"] = statistics.stdev(scores)
        if self.model_distance is not None:
            measures["model_distance"] = self.model_distance
        return measures


def _last_checkpoint_id(manifest: pd.DataFrame, run_dir: Path) -> str:
    last_rows = manifest[manifest["checkpoint_kind"] == "last"]
    if last_rows.empty:
        raise ValueError(f"No 'last' checkpoint found under {run_dir}.")
    return str(last_rows.iloc[0]["checkpoint_id"])


@dataclass(frozen=True)
class ResourceUsage:
    cpu_time_seconds: float | None
    max_process_rss_bytes: float | None
    peak_rss_above_start_bytes: float | None
    max_gpu_memory_allocated_bytes: float | None
    max_gpu_memory_reserved_bytes: float | None
    mean_gpu_utilization_percent: float | None


def resource_usage_up_to(
    run_dir: Path, *, cutoff_algorithm_elapsed_seconds: float
) -> ResourceUsage:
    """CPU/RAM/GPU usage using only ``resource_metrics.csv`` samples taken
    at or before ``cutoff_algorithm_elapsed_seconds`` -- the resource cost
    of reaching a specific budget, not the whole run's eventual maximum
    (which can be reached well after this budget, since a run continues
    until every applicable budget is crossed). CPU time is the total spent
    on algorithm work, in seconds, where two busy cores count twice; the
    percentage itself is not reported because a run that keeps its cores
    busy reads close to 100% whatever it costs. GPU utilization is a mean
    across the samples; RAM and GPU memory are observed maxima.
    ``peak_rss_above_start_bytes`` is the RAM maximum above the
    ``run_start`` sample, which leaves out the memory taken by Python, the
    libraries, and the dataset; it is ``None`` for results recorded before
    that sample existed.
    """
    resource_metrics = read_csv(run_dir / "common" / "resource_metrics.csv")
    if resource_metrics.empty:
        return ResourceUsage(None, None, None, None, None, None)
    scoped = resource_metrics[
        resource_metrics["algorithm_elapsed_seconds"] <= cutoff_algorithm_elapsed_seconds
    ]
    is_start = scoped["record_type"] == "run_start"
    starting_rss = scoped.loc[is_start, "process_rss_bytes"]
    peak_rss_above_start = None
    if not starting_rss.empty:
        # The start sample counts toward the peak, so this is never negative.
        peak_rss_above_start = float(scoped["process_rss_bytes"].max() - starting_rss.iloc[0])
    scoped = scoped[~is_start]
    cpu_time = None
    max_rss = None
    max_gpu_alloc = None
    max_gpu_reserved = None
    mean_gpu_utilization = None
    if scoped["process_cpu_percent"].notna().any():
        # Each percentage covers the interval since the previous sample. The
        # algorithm clock is paused during evaluation, so weighting by its
        # elapsed time leaves evaluation out of the total.
        elapsed = scoped["algorithm_elapsed_seconds"]
        interval_seconds = elapsed.diff().fillna(elapsed)
        cpu_time = float((scoped["process_cpu_percent"] / 100 * interval_seconds).sum())
    if scoped["process_rss_bytes"].notna().any():
        max_rss = float(scoped["process_rss_bytes"].max())
    if scoped["gpu_memory_allocated_bytes"].notna().any():
        max_gpu_alloc = float(scoped["gpu_memory_allocated_bytes"].max())
    if scoped["gpu_memory_reserved_bytes"].notna().any():
        max_gpu_reserved = float(scoped["gpu_memory_reserved_bytes"].max())
    if scoped["gpu_device_utilization_percent"].notna().any():
        mean_gpu_utilization = float(scoped["gpu_device_utilization_percent"].mean())
    return ResourceUsage(
        cpu_time_seconds=cpu_time,
        max_process_rss_bytes=max_rss,
        peak_rss_above_start_bytes=peak_rss_above_start,
        max_gpu_memory_allocated_bytes=max_gpu_alloc,
        max_gpu_memory_reserved_bytes=max_gpu_reserved,
        mean_gpu_utilization_percent=mean_gpu_utilization,
    )


def load_run_summary(run_dir: Path, *, seed: int, algorithm_name: str) -> RunSummary:
    manifest = read_csv(run_dir / "checkpoints" / "checkpoint_manifest.csv")
    checkpoint_id = _last_checkpoint_id(manifest, run_dir)
    aggregation = aggregation_kind_for_algorithm(algorithm_name)

    global_metrics = read_csv(run_dir / "common" / "global_metrics.csv")
    at_checkpoint = global_metrics[global_metrics["checkpoint_id"] == checkpoint_id]

    def _metric_map(split: str, agg: str) -> dict[str, float]:
        rows = at_checkpoint[
            (at_checkpoint["split"] == split) & (at_checkpoint["aggregation"] == agg)
        ]
        return dict(zip(rows["metric_name"], rows["metric_value"].astype(float), strict=True))

    test_metrics = _metric_map("test", aggregation)
    validation_metrics = _metric_map("validation", aggregation)

    agent_test_f1_macro: dict[str, float] = {}
    worst_agent = None
    best_agent = None
    if aggregation == "agent_mean":
        agent_metrics = read_csv(run_dir / "common" / "agent_metrics.csv")
        agent_rows = agent_metrics[
            (agent_metrics["checkpoint_id"] == checkpoint_id)
            & (agent_metrics["split"] == "test")
            & (agent_metrics["metric_name"] == "f1_macro")
        ]
        agent_test_f1_macro = dict(
            zip(agent_rows["agent_id"], agent_rows["metric_value"].astype(float), strict=True)
        )
        min_rows = at_checkpoint[
            (at_checkpoint["split"] == "test")
            & (at_checkpoint["aggregation"] == "agent_min")
            & (at_checkpoint["metric_name"] == "f1_macro")
        ]
        if not min_rows.empty:
            worst_agent = str(min_rows.iloc[0]["source_agent_id"])
        max_rows = at_checkpoint[
            (at_checkpoint["split"] == "test")
            & (at_checkpoint["aggregation"] == "agent_max")
            & (at_checkpoint["metric_name"] == "f1_macro")
        ]
        if not max_rows.empty:
            best_agent = str(max_rows.iloc[0]["source_agent_id"])

    timings = read_csv(run_dir / "common" / "timings.csv")
    run_end_rows = timings[timings["record_type"] == "run_end"]
    final_message_count = (
        float(run_end_rows.iloc[-1]["cumulative_message_count"]) if not run_end_rows.empty else None
    )
    final_communication_bytes = (
        float(run_end_rows.iloc[-1]["cumulative_communication_bytes"])
        if not run_end_rows.empty
        else None
    )

    model_sizes = read_csv(run_dir / "communication" / "model_sizes.csv")
    messages = read_csv(run_dir / "communication" / "messages.csv")
    model_bytes = 0.0
    control_bytes = 0.0
    if not messages.empty and not model_sizes.empty:
        size_by_type = dict(
            zip(model_sizes["type"], model_sizes["size"].astype(float), strict=True)
        )
        for payload_type, size in size_by_type.items():
            count = int((messages["type"] == payload_type).sum())
            if payload_type in CONTROL_PAYLOAD_TYPES:
                control_bytes += count * size
            else:
                model_bytes += count * size

    run_summary_df = read_csv(run_dir / "common" / "run_summary.csv")
    wall_time = algorithm_time = instrumentation_time = training_time = None
    if not run_summary_df.empty:
        row = run_summary_df.iloc[0]
        wall_time = float(row["wall_time_seconds"])
        algorithm_time = float(row["algorithm_time_seconds"])
        instrumentation_time = float(row["instrumentation_time_seconds"])
        training_time = float(row["training_time_seconds"])

    resource_metrics = read_csv(run_dir / "common" / "resource_metrics.csv")
    max_rss = max_gpu_alloc = max_gpu_reserved = None
    if not resource_metrics.empty:
        if resource_metrics["process_rss_bytes"].notna().any():
            max_rss = float(resource_metrics["process_rss_bytes"].max())
        if resource_metrics["gpu_memory_allocated_bytes"].notna().any():
            max_gpu_alloc = float(resource_metrics["gpu_memory_allocated_bytes"].max())
        if resource_metrics["gpu_memory_reserved_bytes"].notna().any():
            max_gpu_reserved = float(resource_metrics["gpu_memory_reserved_bytes"].max())

    energy = read_run_energy(run_dir)

    coalition_sizes: dict[str, list[tuple[int, int]]] = {}
    coalitions_path = run_dir / "coalition" / "coalitions.csv"
    if coalitions_path.exists():
        coalitions = read_csv(coalitions_path)
        for agent_id, group in coalitions.groupby("agent_id"):
            sizes = []
            for _, row in group.iterrows():
                intra = json.loads(row["intra_coalition_agents_json"])
                out = json.loads(row["out_coalition_agents_json"])
                sizes.append((len(intra), len(out)))
            coalition_sizes[str(agent_id)] = sizes

    return RunSummary(
        seed=seed,
        checkpoint_id=checkpoint_id,
        aggregation=aggregation,
        test_metrics=test_metrics,
        validation_metrics=validation_metrics,
        agent_test_f1_macro=agent_test_f1_macro,
        worst_agent=worst_agent,
        best_agent=best_agent,
        final_message_count=final_message_count,
        final_communication_bytes=final_communication_bytes,
        model_bytes=model_bytes,
        control_bytes=control_bytes,
        wall_time_seconds=wall_time,
        algorithm_time_seconds=algorithm_time,
        instrumentation_time_seconds=instrumentation_time,
        training_time_seconds=training_time,
        max_process_rss_bytes=max_rss,
        max_gpu_memory_allocated_bytes=max_gpu_alloc,
        max_gpu_memory_reserved_bytes=max_gpu_reserved,
        energy_joules=energy.joules,
        energy_source=energy.source,
        emissions_mg=energy.emissions_mg,
        carbon_intensity_g_per_kwh=energy.carbon_intensity_g_per_kwh,
        coalition_sizes=coalition_sizes,
    )


def _model_distance(run_dir: Path, checkpoint_id: str) -> float | None:
    path = run_dir / "common" / "model_distance.csv"
    if not path.exists():
        return None
    distances = read_csv(path)
    rows = distances[distances["checkpoint_id"] == checkpoint_id]
    return None if rows.empty else float(rows.iloc[0]["relative_distance"])


def _reached_checkpoint_id(manifest: pd.DataFrame, *, budget_name: str) -> str | None:
    kind = CHECKPOINT_KIND_BY_BUDGET[budget_name]
    rows = manifest[manifest["checkpoint_kind"] == kind]
    if rows.empty:
        return None
    return str(rows.iloc[0]["checkpoint_id"])


def load_budget_run_summary(
    run_dir: Path, *, seed: int, algorithm_name: str, budget_name: str
) -> RunSummary | None:
    """Like :func:`load_run_summary`, but anchored to the checkpoint where
    ``budget_name`` was first reached instead of ``"last"`` -- every
    comparison must use this, never :func:`load_run_summary`. Returns
    ``None`` if this run never reached ``budget_name`` (callers must
    exclude it, never substitute a zero or its whole-run value).

    Quality metrics (test/validation metrics, per-agent F1, and the
    worst/best agent derived from it) are the scores of the models *at* that
    checkpoint, as are cumulative/resource fields (message count, bytes,
    wall/algorithm time, peak RAM/GPU). The one exception is
    ``test_metrics_interval_mean``, the mean of every evaluation from the
    start of the run up to it. That mean rewards learning early and depends on
    how often an algorithm is evaluated, so it never ranks final quality.
    ``instrumentation_time_seconds`` is derived the same
    way the whole-run value is (``wall_time_seconds - algorithm_elapsed_seconds``),
    both available per-checkpoint; ``training_time_seconds`` has no
    per-checkpoint snapshot anywhere in the artifacts (it is accumulated in
    a single process-wide counter read only once, at the very end of the
    run) and is left ``None`` rather than approximated. ``energy_joules``
    and ``emissions_mg`` cover the algorithm's own work up to that checkpoint.
    """
    manifest = read_csv(run_dir / "checkpoints" / "checkpoint_manifest.csv")
    checkpoint_id = _reached_checkpoint_id(manifest, budget_name=budget_name)
    if checkpoint_id is None:
        return None
    aggregation = aggregation_kind_for_algorithm(algorithm_name)

    timings = read_csv(run_dir / "common" / "timings.csv")
    cutoff_rows = timings[timings["checkpoint_id"] == checkpoint_id]
    if cutoff_rows.empty:
        return None
    cutoff_row = cutoff_rows.iloc[0]
    x_field = BUDGET_X_FIELD[budget_name]
    cutoff = float(cutoff_row[x_field])
    cutoff_algorithm_elapsed_seconds = float(cutoff_row["algorithm_elapsed_seconds"])

    evaluation_rows = timings[
        (timings["record_type"] == "evaluation") & (timings[x_field] <= cutoff)
    ]
    interval_checkpoint_ids = set(evaluation_rows["checkpoint_id"])

    global_metrics = read_csv(run_dir / "common" / "global_metrics.csv")
    in_interval = global_metrics[global_metrics["checkpoint_id"].isin(interval_checkpoint_ids)]

    def _metric_mean_map(split: str, agg: str) -> dict[str, float]:
        rows = in_interval[(in_interval["split"] == split) & (in_interval["aggregation"] == agg)]
        if rows.empty:
            return {}
        return {
            str(metric_name): float(group["metric_value"].astype(float).mean())
            for metric_name, group in rows.groupby("metric_name")
        }

    at_budget = global_metrics[
        (global_metrics["checkpoint_id"] == checkpoint_id)
        & (global_metrics["aggregation"] == aggregation)
    ]

    def _metrics_at_budget(split: str) -> dict[str, float]:
        rows = at_budget[at_budget["split"] == split]
        return {
            str(name): float(value)
            for name, value in zip(rows["metric_name"], rows["metric_value"], strict=True)
        }

    test_metrics = _metrics_at_budget("test")
    validation_metrics = _metrics_at_budget("validation")
    pooled_validation_metrics = _metrics_at_budget(POOLED_VALIDATION_SPLIT)

    agent_test_f1_macro: dict[str, float] = {}
    worst_agent = None
    best_agent = None
    if aggregation == "agent_mean":
        agent_metrics = read_csv(run_dir / "common" / "agent_metrics.csv")
        agent_rows = agent_metrics[
            (agent_metrics["checkpoint_id"] == checkpoint_id)
            & (agent_metrics["split"] == "test")
            & (agent_metrics["metric_name"] == "f1_macro")
        ]
        if not agent_rows.empty:
            agent_test_f1_macro = {
                str(agent_id): float(value)
                for agent_id, value in zip(
                    agent_rows["agent_id"], agent_rows["metric_value"], strict=True
                )
            }
            worst_agent = min(agent_test_f1_macro, key=lambda a: agent_test_f1_macro[a])
            best_agent = max(agent_test_f1_macro, key=lambda a: agent_test_f1_macro[a])

    final_message_count = float(cutoff_row["cumulative_message_count"])
    final_communication_bytes = float(cutoff_row["cumulative_communication_bytes"])

    model_sizes = read_csv(run_dir / "communication" / "model_sizes.csv")
    messages = read_csv(run_dir / "communication" / "messages.csv")
    model_bytes = 0.0
    control_bytes = 0.0
    if not messages.empty and not model_sizes.empty:
        # message_index is assigned in send order starting at 1, so it lines
        # up exactly with cumulative_message_count -- the same message every
        # applicable budget counter itself counts.
        messages_in_interval = messages[messages["message_index"] <= final_message_count]
        size_by_type = dict(
            zip(model_sizes["type"], model_sizes["size"].astype(float), strict=True)
        )
        for payload_type, size in size_by_type.items():
            count = int((messages_in_interval["type"] == payload_type).sum())
            if payload_type in CONTROL_PAYLOAD_TYPES:
                control_bytes += count * size
            else:
                model_bytes += count * size

    wall_time = float(cutoff_row["wall_time_seconds"])
    algorithm_time = cutoff_algorithm_elapsed_seconds
    instrumentation_time = wall_time - algorithm_time
    training_time = None

    resources = resource_usage_up_to(
        run_dir, cutoff_algorithm_elapsed_seconds=cutoff_algorithm_elapsed_seconds
    )

    checkpoint_joules = cutoff_row.get("algorithm_energy_joules")
    energy = (
        RunEnergy()
        if pd.isna(checkpoint_joules)
        else read_run_energy(run_dir, joules=float(checkpoint_joules))
    )

    coalition_sizes: dict[str, list[tuple[int, int]]] = {}
    coalitions_path = run_dir / "coalition" / "coalitions.csv"
    if coalitions_path.exists():
        coalitions = read_csv(coalitions_path)
        coalitions = coalitions[
            coalitions["algorithm_elapsed_seconds"] <= cutoff_algorithm_elapsed_seconds
        ]
        for agent_id, group in coalitions.groupby("agent_id"):
            sizes = []
            for _, row in group.iterrows():
                intra = json.loads(row["intra_coalition_agents_json"])
                out = json.loads(row["out_coalition_agents_json"])
                sizes.append((len(intra), len(out)))
            coalition_sizes[str(agent_id)] = sizes

    return RunSummary(
        seed=seed,
        checkpoint_id=checkpoint_id,
        aggregation=aggregation,
        test_metrics=test_metrics,
        validation_metrics=validation_metrics,
        agent_test_f1_macro=agent_test_f1_macro,
        worst_agent=worst_agent,
        best_agent=best_agent,
        final_message_count=final_message_count,
        final_communication_bytes=final_communication_bytes,
        model_bytes=model_bytes,
        control_bytes=control_bytes,
        wall_time_seconds=wall_time,
        algorithm_time_seconds=algorithm_time,
        instrumentation_time_seconds=instrumentation_time,
        training_time_seconds=training_time,
        max_process_rss_bytes=resources.max_process_rss_bytes,
        max_gpu_memory_allocated_bytes=resources.max_gpu_memory_allocated_bytes,
        max_gpu_memory_reserved_bytes=resources.max_gpu_memory_reserved_bytes,
        energy_joules=energy.joules,
        energy_source=energy.source,
        emissions_mg=energy.emissions_mg,
        carbon_intensity_g_per_kwh=energy.carbon_intensity_g_per_kwh,
        coalition_sizes=coalition_sizes,
        pooled_validation_metrics=pooled_validation_metrics,
        test_metrics_interval_mean=_metric_mean_map("test", aggregation),
        model_distance=_model_distance(run_dir, checkpoint_id),
    )
