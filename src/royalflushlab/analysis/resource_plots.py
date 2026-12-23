"""Hardware-usage plots, scoped to the moment each run reached a budget."""

from __future__ import annotations

import statistics
from pathlib import Path

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from royalflushlab.analysis.aggregate import ResourceUsage, resource_usage_up_to
from royalflushlab.analysis.plots import PANEL_FIGURE_WIDTH, _write_figure
from royalflushlab.analysis.scan import ExperimentRecord
from royalflushlab.registries.algorithms import display_name_for_algorithm

BYTES_PER_MB = 1_000_000


def plot_resource_usage_up_to_budget(
    record_by_algorithm: dict[str, ExperimentRecord],
    *,
    elapsed_cutoff_by_run: dict[Path, float],
    output_path: Path,
) -> None:
    """Scoped to each run's own resource samples up to the moment a
    specific budget was reached (``elapsed_cutoff_by_run``, from
    :func:`royalflushlab.analysis.trajectories.budget_reached_x_values`,
    called with ``x_field="algorithm_elapsed_seconds"``) -- the resource
    cost of reaching that budget, not the whole run's eventual maximum
    (which can be reached well after this budget, since a run continues
    until every applicable budget is crossed). A run absent from
    ``elapsed_cutoff_by_run`` never reached this budget and is excluded.

    CPU time (s) and memory (MB) use separate panels because their units and
    magnitudes differ. CPU time is the mean across seeds with SD error bars
    (none for a single seed); memory is the maximum across seeds. One bar
    per algorithm for each of CPU, RAM, and GPU memory. The GPU trace is
    included only when at least one algorithm has a real (non-null) value:
    on a ``device: cpu`` study, every run's GPU fields are hard-``None`` by
    construction
    (``royalflushlab.artifacts.resource_metrics.sample_resources``), so a
    flat all-zero "Max GPU memory allocated" bar would carry no information;
    it is omitted entirely rather than rendered misleadingly.
    """
    algos = sorted(record_by_algorithm)
    cpu_by_algo: dict[str, list[float]] = {}
    rss_by_algo: dict[str, float] = {}
    gpu_by_algo: dict[str, float] = {}
    has_data = False
    has_gpu_data = False
    for algo_name in algos:
        cpu_values: list[float] = []
        rss_values: list[float] = []
        gpu_values: list[float] = []
        for run in record_by_algorithm[algo_name].runs:
            cutoff = elapsed_cutoff_by_run.get(run.run_dir)
            if cutoff is None:
                continue
            usage = resource_usage_up_to(run.run_dir, cutoff_algorithm_elapsed_seconds=cutoff)
            if usage.cpu_time_seconds is not None:
                cpu_values.append(usage.cpu_time_seconds)
            if usage.max_process_rss_bytes is not None:
                rss_values.append(usage.max_process_rss_bytes)
            if usage.max_gpu_memory_allocated_bytes is not None:
                gpu_values.append(usage.max_gpu_memory_allocated_bytes)
        if cpu_values or rss_values or gpu_values:
            has_data = True
        if gpu_values:
            has_gpu_data = True
        cpu_by_algo[algo_name] = cpu_values
        rss_by_algo[algo_name] = max(rss_values) if rss_values else 0.0
        gpu_by_algo[algo_name] = max(gpu_values) if gpu_values else 0.0
    if not has_data:
        return

    algo_labels = [display_name_for_algorithm(a) for a in algos]
    figure = make_subplots(
        rows=1, cols=2, subplot_titles=("CPU time (s), mean ± SD", "Memory (MB)")
    )
    figure.add_trace(
        go.Bar(
            x=algo_labels,
            y=[statistics.mean(cpu_by_algo[a]) if cpu_by_algo[a] else None for a in algos],
            error_y={
                "type": "data",
                "array": [
                    statistics.stdev(cpu_by_algo[a]) if len(cpu_by_algo[a]) > 1 else None
                    for a in algos
                ],
            },
            name="Mean CPU time (s)",
        ),
        row=1,
        col=1,
    )
    figure.add_trace(
        go.Bar(
            x=algo_labels,
            y=[rss_by_algo[a] / BYTES_PER_MB for a in algos],
            name="Max RAM used (MB)",
        ),
        row=1,
        col=2,
    )
    if has_gpu_data:
        figure.add_trace(
            go.Bar(
                x=algo_labels,
                y=[gpu_by_algo[a] / BYTES_PER_MB for a in algos],
                name="Max GPU memory allocated (MB)",
            ),
            row=1,
            col=2,
        )
    figure.update_layout(
        barmode="group",
        title="Resource use up to budget reached",
        template="plotly_white",
        width=PANEL_FIGURE_WIDTH,
    )
    figure.update_xaxes(dtick=1)
    _write_figure(figure, output_path)


def plot_gpu_usage_up_to_budget(
    record_by_algorithm: dict[str, ExperimentRecord],
    *,
    elapsed_cutoff_by_run: dict[Path, float],
    output_path: Path,
) -> None:
    """GPU utilization and memory up to the moment each run reached a budget,
    scoped like :func:`plot_resource_usage_up_to_budget`. Utilization is the
    mean across runs of each run's mean; memory is the maximum across runs.
    A panel without any recorded value is left out (older CUDA results have
    memory but no utilization), and a CPU study writes nothing."""
    algos = sorted(record_by_algorithm)
    usage_by_algo: dict[str, list[ResourceUsage]] = {
        algo_name: [
            resource_usage_up_to(run.run_dir, cutoff_algorithm_elapsed_seconds=cutoff)
            for run in record_by_algorithm[algo_name].runs
            if (cutoff := elapsed_cutoff_by_run.get(run.run_dir)) is not None
        ]
        for algo_name in algos
    }
    utilization: list[float | None] = []
    allocated: list[float | None] = []
    reserved: list[float | None] = []
    for algo_name in algos:
        usages = usage_by_algo[algo_name]
        percents = [
            u.mean_gpu_utilization_percent
            for u in usages
            if u.mean_gpu_utilization_percent is not None
        ]
        utilization.append(statistics.mean(percents) if percents else None)
        allocated.append(max_megabytes([u.max_gpu_memory_allocated_bytes for u in usages]))
        reserved.append(max_megabytes([u.max_gpu_memory_reserved_bytes for u in usages]))

    candidate_panels = (
        ("Utilization (%)", (("Mean GPU utilization (%)", utilization),)),
        (
            "Memory (MB)",
            (
                ("Max GPU memory allocated (MB)", allocated),
                ("Max GPU memory reserved (MB)", reserved),
            ),
        ),
    )
    panels = [
        (title, traces)
        for title, traces in candidate_panels
        if any(value is not None for _, values in traces for value in values)
    ]
    if not panels:
        return

    algo_labels = [display_name_for_algorithm(a) for a in algos]
    figure = make_subplots(rows=1, cols=len(panels), subplot_titles=[title for title, _ in panels])
    for col, (_, traces) in enumerate(panels, start=1):
        for name, values in traces:
            figure.add_trace(go.Bar(x=algo_labels, y=values, name=name), row=1, col=col)
    figure.update_layout(
        barmode="group",
        title="GPU usage up to budget reached",
        template="plotly_white",
        width=PANEL_FIGURE_WIDTH,
    )
    figure.update_xaxes(dtick=1)
    _write_figure(figure, output_path)


def max_megabytes(byte_values: list[float | None]) -> float | None:
    known = [value for value in byte_values if value is not None]
    return max(known) / BYTES_PER_MB if known else None
