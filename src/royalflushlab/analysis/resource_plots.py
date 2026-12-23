"""Hardware-usage plots, scoped to the moment each run reached a budget.

Every bar is a mean across seeds with SD error bars: a run is first reduced to
one value (its total CPU time, its peak memory, its mean GPU utilization), so
the seed stays the independent unit. A single seed has no error bar, because
its SD is unknown rather than zero.
"""

from __future__ import annotations

import statistics
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from royalflushlab.analysis.aggregate import ResourceUsage, resource_usage_up_to
from royalflushlab.analysis.plots import PANEL_FIGURE_WIDTH, _write_figure
from royalflushlab.analysis.scan import ExperimentRecord
from royalflushlab.registries.algorithms import display_name_for_algorithm

BYTES_PER_MB = 1_000_000

Trace = tuple[str, str, float]
"""Legend name, :class:`ResourceUsage` field, and the divisor for its unit."""

Panel = tuple[str, tuple[Trace, ...]]

RAM_TRACE: Trace = ("Mean peak RAM above start (MB)", "peak_rss_above_start_bytes", BYTES_PER_MB)
GPU_ALLOCATED_TRACE: Trace = (
    "Mean peak GPU memory allocated (MB)",
    "max_gpu_memory_allocated_bytes",
    BYTES_PER_MB,
)
GPU_RESERVED_TRACE: Trace = (
    "Mean peak GPU memory reserved (MB)",
    "max_gpu_memory_reserved_bytes",
    BYTES_PER_MB,
)
MEMORY_TITLE = "Peak memory (MB), mean ± SD"

RESOURCE_PANELS: tuple[Panel, ...] = (
    ("CPU time (s), mean ± SD", (("Mean CPU time (s)", "cpu_time_seconds", 1),)),
    (MEMORY_TITLE, (RAM_TRACE, GPU_ALLOCATED_TRACE)),
)
GPU_PANELS: tuple[Panel, ...] = (
    (
        "Utilization (%), mean ± SD",
        (("Mean GPU utilization (%)", "mean_gpu_utilization_percent", 1),),
    ),
    (MEMORY_TITLE, (GPU_ALLOCATED_TRACE, GPU_RESERVED_TRACE)),
)


def plot_resource_usage_up_to_budget(
    record_by_algorithm: dict[str, ExperimentRecord],
    *,
    elapsed_cutoff_by_run: dict[Path, float],
    output_path: Path,
) -> None:
    """CPU time and peak memory each run needed to reach a budget, not the
    whole run's eventual totals (a run continues until every applicable budget
    is crossed). ``elapsed_cutoff_by_run`` comes from
    :func:`royalflushlab.analysis.trajectories.budget_reached_x_values`, called
    with ``x_field="algorithm_elapsed_seconds"``; a run absent from it never
    reached this budget and is excluded. RAM is measured above each run's
    starting level, and is left out for results that did not record it."""
    _plot_usage_panels(
        record_by_algorithm,
        RESOURCE_PANELS,
        elapsed_cutoff_by_run=elapsed_cutoff_by_run,
        title="Resource use up to budget reached",
        output_path=output_path,
    )


def plot_gpu_usage_up_to_budget(
    record_by_algorithm: dict[str, ExperimentRecord],
    *,
    elapsed_cutoff_by_run: dict[Path, float],
    output_path: Path,
) -> None:
    """GPU utilization and peak memory, scoped like
    :func:`plot_resource_usage_up_to_budget`. A CPU study writes nothing, and
    older CUDA results, which have no utilization, show only memory."""
    _plot_usage_panels(
        record_by_algorithm,
        GPU_PANELS,
        elapsed_cutoff_by_run=elapsed_cutoff_by_run,
        title="GPU usage up to budget reached",
        output_path=output_path,
    )


def _plot_usage_panels(
    record_by_algorithm: dict[str, ExperimentRecord],
    panels: tuple[Panel, ...],
    *,
    elapsed_cutoff_by_run: dict[Path, float],
    title: str,
    output_path: Path,
) -> None:
    """Traces and panels without any recorded value are left out rather than
    drawn as misleading zeros; nothing is written when none remain."""
    algos = sorted(record_by_algorithm)
    usages_by_algo = {
        algo_name: [
            resource_usage_up_to(run.run_dir, cutoff_algorithm_elapsed_seconds=cutoff)
            for run in record_by_algorithm[algo_name].runs
            if (cutoff := elapsed_cutoff_by_run.get(run.run_dir)) is not None
        ]
        for algo_name in algos
    }
    drawn_panels: list[tuple[str, list[go.Bar]]] = []
    for panel_title, traces in panels:
        bars = [bar for trace in traces if (bar := _usage_bar(usages_by_algo, trace))]
        if bars:
            drawn_panels.append((panel_title, bars))
    if not drawn_panels:
        return

    figure = make_subplots(
        rows=1,
        cols=len(drawn_panels),
        subplot_titles=[panel_title for panel_title, _ in drawn_panels],
    )
    for col, (_, bars) in enumerate(drawn_panels, start=1):
        for bar in bars:
            figure.add_trace(bar, row=1, col=col)
    figure.update_layout(
        barmode="group", title=title, template="plotly_white", width=PANEL_FIGURE_WIDTH
    )
    figure.update_xaxes(dtick=1)
    _write_figure(figure, output_path)


def _usage_bar(usages_by_algo: dict[str, list[ResourceUsage]], trace: Trace) -> go.Bar | None:
    name, field, divisor = trace
    values_by_algo = {
        algo_name: [
            value / divisor for usage in usages if (value := getattr(usage, field)) is not None
        ]
        for algo_name, usages in usages_by_algo.items()
    }
    return seed_mean_bar(name, values_by_algo)


def seed_mean_bar(name: str, values_by_algo: dict[str, list[float]]) -> go.Bar | None:
    """Mean ± SD bars from one value per seed; ``None`` without any value."""
    if not any(values_by_algo.values()):
        return None
    # NaN in a float array, because plotly draws None as an SD of zero.
    deviations = np.array(
        [
            statistics.stdev(values) if len(values) > 1 else np.nan
            for values in values_by_algo.values()
        ]
    )
    return go.Bar(
        x=[display_name_for_algorithm(algo_name) for algo_name in values_by_algo],
        y=[statistics.mean(values) if values else None for values in values_by_algo.values()],
        error_y={"type": "data", "array": deviations},
        name=name,
    )
