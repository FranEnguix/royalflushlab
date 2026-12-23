"""Hardware-usage plots, scoped to the moment each run reached a budget."""

from __future__ import annotations

from pathlib import Path

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from royalflushlab.analysis.aggregate import resource_usage_up_to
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

    CPU utilization (%) and memory (MB) use separate panels because their
    units and magnitudes differ. One bar per algorithm for each of CPU, RAM,
    and GPU memory. The GPU trace is included only when at least one
    algorithm has a real (non-null) value: on a ``device: cpu`` study,
    every run's GPU fields are hard-``None`` by construction
    (``royalflushlab.artifacts.resource_metrics.sample_resources``), so a
    flat all-zero "Max GPU memory allocated" bar would carry no
    information; it is omitted entirely rather than rendered misleadingly.
    """
    algos = sorted(record_by_algorithm)
    cpu_by_algo: dict[str, float] = {}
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
            if usage.mean_cpu_percent is not None:
                cpu_values.append(usage.mean_cpu_percent)
            if usage.max_process_rss_bytes is not None:
                rss_values.append(usage.max_process_rss_bytes)
            if usage.max_gpu_memory_allocated_bytes is not None:
                gpu_values.append(usage.max_gpu_memory_allocated_bytes)
        if cpu_values or rss_values or gpu_values:
            has_data = True
        if gpu_values:
            has_gpu_data = True
        cpu_by_algo[algo_name] = max(cpu_values) if cpu_values else 0.0
        rss_by_algo[algo_name] = max(rss_values) if rss_values else 0.0
        gpu_by_algo[algo_name] = max(gpu_values) if gpu_values else 0.0
    if not has_data:
        return

    algo_labels = [display_name_for_algorithm(a) for a in algos]
    figure = make_subplots(rows=1, cols=2, subplot_titles=("CPU (%)", "Memory (MB)"))
    figure.add_trace(
        go.Bar(x=algo_labels, y=[cpu_by_algo[a] for a in algos], name="Mean CPU utilization (%)"),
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
