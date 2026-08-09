"""Builds the required plots for one comparison cell using plotly/kaleido."""

from __future__ import annotations

import json
from pathlib import Path

import plotly.graph_objects as go

from royalflushlab.analysis.aggregate import RunSummary, resource_usage_up_to
from royalflushlab.analysis.csv_reader import read_csv
from royalflushlab.analysis.metric_names import display_metric_name as _display_metric_name
from royalflushlab.analysis.scan import ExperimentRecord
from royalflushlab.analysis.trajectories import (
    BUDGET_AXIS_TITLE,
    TrajectoryPoint,
    async_trajectory,
    global_round_trajectory,
    round_duration_trajectory,
)
from royalflushlab.registries.algorithms import (
    aggregation_kind_for_algorithm,
    display_name_for_algorithm,
    get_algorithm_info,
)
from royalflushlab.topology.naming import subscript_label_for_id, subscript_label_for_owner


def _write_figure(figure: go.Figure, output_path: Path) -> None:
    """Writes the static PNG (used everywhere else, e.g. the manifest) and an
    interactive HTML alongside it, at the same path with a ``.html`` suffix."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.write_image(str(output_path))
    figure.write_html(str(output_path.with_suffix(".html")), include_plotlyjs="cdn")


def _class_labels(run_dir: Path) -> dict[int, str]:
    """Maps numeric class_id -> human-readable class_label from the
    experiment-level ``classes.csv`` (one directory above any ``run_seed*``),
    capitalized (first letter upper, rest lower -- e.g. dataset labels like
    ``SEKER`` become ``Seker``, not left in all-caps or title-cased)."""
    classes = read_csv(run_dir.parent / "classes.csv")
    if classes.empty:
        return {}
    return {
        int(row["class_id"]): str(row["class_label"]).capitalize() for _, row in classes.iterrows()
    }


def _add_mean_sd_band(
    figure: go.Figure,
    points: list[TrajectoryPoint],
    *,
    name: str,
    color: str | None = None,
    legendgroup: str | None = None,
    showlegend: bool = True,
    row: int | None = None,
    col: int | None = None,
) -> None:
    # The band is drawn only across contiguous runs of points with n >= 2 (a
    # defined SD); a point with n < 2 has an unknown, not zero, SD (design
    # doc: "standard deviation is empty rather than zero"), so it must leave
    # a visible gap in the band rather than pinch it to zero width.
    segment: list[TrajectoryPoint] = []

    def flush_segment() -> None:
        if len(segment) < 2:
            return
        xs = [p.x for p in segment]
        upper = [p.mean + (p.sd or 0.0) for p in segment]
        lower = [p.mean - (p.sd or 0.0) for p in segment]
        figure.add_trace(
            go.Scatter(
                x=xs + xs[::-1],
                y=upper + lower[::-1],
                fill="toself",
                line={"width": 0},
                showlegend=False,
                opacity=0.2,
                fillcolor=color,
                legendgroup=legendgroup,
            ),
            row=row,
            col=col,
        )

    for point in points:
        if point.sd is not None:
            segment.append(point)
        else:
            flush_segment()
            segment = []
    flush_segment()

    xs = [p.x for p in points]
    means = [p.mean for p in points]
    figure.add_trace(
        go.Scatter(
            x=xs,
            y=means,
            mode="lines+markers",
            name=name,
            line={"color": color} if color else {},
            legendgroup=legendgroup,
            showlegend=showlegend,
        ),
        row=row,
        col=col,
    )


def plot_metric_over_axis(
    record_by_algorithm: dict[str, ExperimentRecord],
    *,
    metric_name: str,
    x_field: str,
    x_title: str,
    output_path: Path,
    cutoff_by_run: dict[Path, float] | None = None,
) -> None:
    """``cutoff_by_run`` (e.g. from
    :func:`royalflushlab.analysis.trajectories.budget_reached_x_values`)
    restricts every algorithm's trajectory to data from the beginning of
    the run up to that run's own cutoff -- for a fair per-budget
    comparison, never including data recorded after that specific budget
    was reached. A run absent from ``cutoff_by_run`` never reached the
    budget being scoped to and is excluded outright, not shown with its
    whole-run data instead. Only applies to the grid-aligned path (ignored
    for the exact ``global_round`` alignment, which is never used for a
    budget-scoped resource axis)."""
    figure = go.Figure()
    for algo_name in sorted(record_by_algorithm):
        record = record_by_algorithm[algo_name]
        run_dirs = [r.run_dir for r in record.runs]
        aggregation = aggregation_kind_for_algorithm(algo_name)
        if get_algorithm_info(algo_name).round_kind == "global" and x_field == "global_round":
            points = global_round_trajectory(
                run_dirs, metric_name=metric_name, aggregation=aggregation
            )
        else:
            points = async_trajectory(
                run_dirs,
                metric_name=metric_name,
                aggregation=aggregation,
                x_field=x_field,
                cutoff_by_run=cutoff_by_run,
            )
        if points:
            _add_mean_sd_band(figure, points, name=display_name_for_algorithm(algo_name))

    display_name = _display_metric_name(metric_name)
    figure.update_layout(
        title=f"{display_name} vs {x_title}",
        xaxis_title=x_title,
        yaxis_title=display_name,
        template="plotly_white",
    )
    _write_figure(figure, output_path)


def plot_round_duration(
    record_by_algorithm: dict[str, ExperimentRecord], *, output_path: Path
) -> None:
    """Real elapsed seconds spent completing each round, aligned by round
    index, one line per algorithm.

    "Round" means a different unit of work per algorithm family: a
    synchronous algorithm's one shared ``global_round`` (e.g.
    ``col``/``fedavg``) versus one agent's own asynchronous ``local_round``
    (e.g. ``acol`` and every coalition variant) --
    :attr:`royalflushlab.registries.algorithms.AlgorithmInfo.round_kind`
    picks the matching column per algorithm (see
    :func:`royalflushlab.analysis.trajectories.round_duration_trajectory`).
    This compares each algorithm's own round cost across the run, not a
    literal "round N is the same amount of work everywhere" claim.
    """
    figure = go.Figure()
    for algo_name in sorted(record_by_algorithm):
        record = record_by_algorithm[algo_name]
        run_dirs = [r.run_dir for r in record.runs]
        round_kind = f"{get_algorithm_info(algo_name).round_kind}_round"
        points = round_duration_trajectory(run_dirs, round_kind=round_kind)
        if points:
            _add_mean_sd_band(figure, points, name=display_name_for_algorithm(algo_name))

    figure.update_layout(
        title="Time per round (seconds)",
        xaxis_title="Round index",
        yaxis_title="Seconds",
        template="plotly_white",
    )
    _write_figure(figure, output_path)


def _algorithm_color_map(algo_names: list[str]) -> dict[str, str]:
    """A stable color per algorithm, assigned by sorted name so the same
    algorithm always gets the same color across separately-rendered panels
    (e.g. each distribution's own subplot in
    :func:`plot_learning_curves_by_distribution`)."""
    import plotly.colors as pc

    palette = pc.qualitative.Dark24
    return {name: palette[i % len(palette)] for i, name in enumerate(sorted(algo_names))}


def plot_learning_curves_by_distribution(
    trajectories_by_distribution: dict[str, dict[str, list[TrajectoryPoint]]],
    *,
    metric_name: str,
    x_title: str,
    output_path: Path,
) -> None:
    """One panel per data distribution, ordered least- to most-heterogeneous
    (IID, then Dirichlet by descending alpha), every panel plotting the same
    algorithms with identical colors/styles and a shared y-axis range so
    they are directly comparable. Each panel's mean +/- SD band is computed
    entirely from that one distribution's own seeds -- distributions are
    never averaged together, only placed side by side.
    """
    from plotly.subplots import make_subplots

    from royalflushlab.analysis.comparison_cell import (
        distribution_display_name,
        heterogeneity_sort_key,
    )

    distributions = sorted(trajectories_by_distribution, key=heterogeneity_sort_key)
    if not distributions:
        return
    algo_names = sorted({a for d in trajectories_by_distribution.values() for a in d})
    if not algo_names:
        return
    colors = _algorithm_color_map(algo_names)

    figure = make_subplots(
        rows=1,
        cols=len(distributions),
        subplot_titles=[distribution_display_name(d) for d in distributions],
        shared_yaxes=True,
    )
    seen_legend: set[str] = set()
    for col, distribution in enumerate(distributions, start=1):
        for algo_name in algo_names:
            points = trajectories_by_distribution[distribution].get(algo_name)
            if not points:
                continue
            _add_mean_sd_band(
                figure,
                points,
                name=display_name_for_algorithm(algo_name),
                color=colors[algo_name],
                legendgroup=algo_name,
                showlegend=algo_name not in seen_legend,
                row=1,
                col=col,
            )
            seen_legend.add(algo_name)

    display_name = _display_metric_name(metric_name)
    figure.update_layout(
        title=f"{display_name} learning curves by distribution", template="plotly_white"
    )
    figure.update_xaxes(title_text=x_title)
    figure.update_yaxes(title_text=display_name, col=1)
    _write_figure(figure, output_path)


def _per_distribution_summary_points(
    values_by_algorithm: dict[str, dict[str, list[float]]],
    distributions: list[str],
    *,
    analysis_seed: int,
) -> dict[str, tuple[list[str], list[float], list[float]]]:
    """``algo_name -> (x labels, means, 95% bootstrap-CI half-widths)``
    across the distributions where this algorithm has at least one
    observed value; a distribution missing entirely for an algorithm is
    skipped for that algorithm rather than plotted as zero."""
    from royalflushlab.analysis.comparison_cell import distribution_display_name
    from royalflushlab.analysis.statistics import summarize

    result: dict[str, tuple[list[str], list[float], list[float]]] = {}
    for algo_name in sorted(values_by_algorithm):
        xs: list[str] = []
        ys: list[float] = []
        errors: list[float] = []
        for distribution in distributions:
            values = values_by_algorithm[algo_name].get(distribution)
            if not values:
                continue
            summary = summarize(values, analysis_seed=analysis_seed)
            ci_low = summary.ci_low if summary.ci_low is not None else summary.mean
            ci_high = summary.ci_high if summary.ci_high is not None else summary.mean
            xs.append(distribution_display_name(distribution))
            ys.append(summary.mean)
            errors.append(max(ci_high - summary.mean, summary.mean - ci_low))
        if xs:
            result[algo_name] = (xs, ys, errors)
    return result


def plot_robustness_to_heterogeneity(
    values_by_algorithm: dict[str, dict[str, list[float]]],
    *,
    metric_name: str,
    analysis_seed: int,
    output_path: Path,
) -> None:
    """One line per algorithm, x-axis ordered from least to most
    heterogeneous (IID -> lowest Dirichlet alpha), y-axis mean +/- 95%
    bootstrap CI across seeds -- shows how each algorithm degrades as
    heterogeneity increases. Distributions are never averaged together;
    each x position is its own independent seed-level aggregation.
    """
    from royalflushlab.analysis.comparison_cell import heterogeneity_sort_key

    distributions = sorted(
        {d for algo_values in values_by_algorithm.values() for d in algo_values},
        key=heterogeneity_sort_key,
    )
    if not distributions:
        return
    points_by_algo = _per_distribution_summary_points(
        values_by_algorithm, distributions, analysis_seed=analysis_seed
    )
    if not points_by_algo:
        return
    figure = go.Figure()
    for algo_name, (xs, ys, errors) in points_by_algo.items():
        figure.add_trace(
            go.Scatter(
                x=xs,
                y=ys,
                error_y={"type": "data", "array": errors},
                mode="lines+markers",
                name=display_name_for_algorithm(algo_name),
            )
        )
    display_name = _display_metric_name(metric_name)
    figure.update_layout(
        title=f"Robustness to heterogeneity ({display_name})",
        xaxis_title="Data distribution",
        yaxis_title=display_name,
        template="plotly_white",
    )
    _write_figure(figure, output_path)


def plot_final_results_grouped(
    values_by_algorithm: dict[str, dict[str, list[float]]],
    *,
    metric_name: str,
    analysis_seed: int,
    output_path: Path,
) -> None:
    """Grouped point plot: one column of points per distribution, one color
    per algorithm, mean +/- 95% bootstrap CI -- the plotted counterpart of
    :func:`royalflushlab.analysis.tables.final_results_table`.
    """
    from royalflushlab.analysis.comparison_cell import heterogeneity_sort_key

    distributions = sorted(
        {d for algo_values in values_by_algorithm.values() for d in algo_values},
        key=heterogeneity_sort_key,
    )
    if not distributions:
        return
    points_by_algo = _per_distribution_summary_points(
        values_by_algorithm, distributions, analysis_seed=analysis_seed
    )
    if not points_by_algo:
        return
    figure = go.Figure()
    for algo_name, (xs, ys, errors) in points_by_algo.items():
        figure.add_trace(
            go.Scatter(
                x=xs,
                y=ys,
                error_y={"type": "data", "array": errors},
                mode="markers",
                marker={"size": 10},
                name=display_name_for_algorithm(algo_name),
            )
        )
    display_name = _display_metric_name(metric_name)
    figure.update_layout(
        title=f"Final results by distribution ({display_name})",
        xaxis_title="Data distribution",
        yaxis_title=display_name,
        template="plotly_white",
    )
    _write_figure(figure, output_path)


def plot_reached_budget_distribution(
    runs_by_algorithm: dict[str, list[RunSummary]],
    *,
    metric_name: str,
    budget_name: str,
    output_path: Path,
) -> None:
    """Boxplot of ``metric_name`` across every run's own summary, expected
    to be built via
    :func:`royalflushlab.analysis.aggregate.load_budget_run_summary` for
    this same ``budget_name`` (an interval mean from the start of the run
    up to the checkpoint where ``budget_name`` was first reached, never a
    single point-in-time snapshot or the ``"last"`` checkpoint).

    A run terminates only once every applicable budget has been reached
    (:doc:`../budgets`), but different budgets are typically first crossed
    at different points within the same run; this compares algorithms at
    the moment they each spent the *same* resource, regardless of what
    stage they were otherwise at. Callers must exclude a run that never
    reached this specific budget entirely (never substitute its ``"last"``
    or whole-run value).
    """
    figure = go.Figure()
    has_data = False
    for algo_name in sorted(runs_by_algorithm):
        values = [
            s.test_metrics[metric_name]
            for s in runs_by_algorithm[algo_name]
            if metric_name in s.test_metrics
        ]
        if values:
            has_data = True
            figure.add_trace(
                go.Box(y=values, name=display_name_for_algorithm(algo_name), boxpoints="all")
            )
    if not has_data:
        return  # no run in this cell ever reached this budget; nothing to show
    display_name = _display_metric_name(metric_name)
    budget_display = BUDGET_AXIS_TITLE.get(budget_name, budget_name)
    figure.update_layout(
        title=f"{display_name} when {budget_display} budget reached",
        yaxis_title=display_name,
        template="plotly_white",
    )
    _write_figure(figure, output_path)


def plot_worst_vs_mean_agent(
    runs_by_algorithm: dict[str, list[RunSummary]], *, output_path: Path
) -> None:
    figure = go.Figure()
    for algo_name in sorted(runs_by_algorithm):
        summaries = [
            s
            for s in runs_by_algorithm[algo_name]
            if s.aggregation == "agent_mean" and s.agent_test_f1_macro
        ]
        if not summaries:
            continue
        mean_values = [s.test_metrics.get("f1_macro") for s in summaries]
        worst_values = [min(s.agent_test_f1_macro.values()) for s in summaries]
        figure.add_trace(
            go.Scatter(
                x=mean_values,
                y=worst_values,
                mode="markers",
                name=display_name_for_algorithm(algo_name),
            )
        )
    figure.update_layout(
        title="Worst-agent vs mean-agent macro F1",
        xaxis_title="Mean-agent F1 macro",
        yaxis_title="Worst-agent F1 macro",
        template="plotly_white",
    )
    _write_figure(figure, output_path)


CHANNEL_DISPLAY_NAMES = {
    "epsilon": "Epsilon (consensus-learning)",
    "degree": "Degree (consensus-weighted)",
    "model": "Model exchange",
}


def _payload_channel(payload_type: str) -> str:
    """Buckets a raw ``messages.csv``/``model_sizes.csv`` ``type`` value into
    one of exactly three channels: the two small control-payload types used
    by the CoL/CowL families, and "model" for everything else -- every
    topic that carries the actual model parameters (``consensus_exchange``,
    ``server_broadcast``, ``client_update``, ``initial_model_distribution``,
    ``semantic_bootstrap``, ...) collapses into this one channel, since the
    payload ``type`` for all of them is the model architecture identifier."""
    if payload_type in ("epsilon", "degree"):
        return payload_type
    return "model"


def _message_composition_totals(
    record_by_algorithm: dict[str, ExperimentRecord],
) -> tuple[dict[str, dict[str, float]], dict[str, dict[str, float]]]:
    """Per algorithm, sums bytes and message counts grouped by channel
    (epsilon / degree / model exchange)."""
    bytes_by_algo: dict[str, dict[str, float]] = {}
    counts_by_algo: dict[str, dict[str, float]] = {}
    for algo_name, record in record_by_algorithm.items():
        byte_totals: dict[str, float] = {}
        count_totals: dict[str, float] = {}
        for run in record.runs:
            messages = read_csv(run.run_dir / "communication" / "messages.csv")
            sizes = read_csv(run.run_dir / "communication" / "model_sizes.csv")
            if messages.empty or sizes.empty:
                continue
            size_by_type = dict(zip(sizes["type"], sizes["size"].astype(float), strict=True))
            messages = messages.copy()
            messages["bytes"] = messages["type"].map(size_by_type).fillna(0.0)
            messages["channel"] = messages["type"].map(_payload_channel)
            for channel, group in messages.groupby("channel"):
                byte_totals[channel] = byte_totals.get(channel, 0.0) + float(group["bytes"].sum())
                count_totals[channel] = count_totals.get(channel, 0.0) + float(len(group))
        bytes_by_algo[algo_name] = byte_totals
        counts_by_algo[algo_name] = count_totals
    return bytes_by_algo, counts_by_algo


def plot_message_composition(
    record_by_algorithm: dict[str, ExperimentRecord], *, output_path: Path
) -> None:
    """Message and raw-byte composition by channel: epsilon (CoL-family
    control messages), degree (CowL-family control messages), and model
    exchange (every topic that carries the model parameters themselves --
    consensus exchange, server broadcast, client update, initial model
    distribution, semantic bootstrap, ...), as a 1x2 grid (design doc,
    required plot 5)."""
    from plotly.subplots import make_subplots

    algos = sorted(record_by_algorithm)
    algo_labels = [display_name_for_algorithm(a) for a in algos]
    bytes_by_algo, counts_by_algo = _message_composition_totals(record_by_algorithm)

    figure = make_subplots(
        rows=1, cols=2, subplot_titles=("Bytes by channel", "Messages by channel")
    )
    panels = ((bytes_by_algo, 1), (counts_by_algo, 2))
    for totals_by_algo, col in panels:
        for channel in ("epsilon", "degree", "model"):
            figure.add_trace(
                go.Bar(
                    x=algo_labels,
                    y=[totals_by_algo[a].get(channel, 0.0) for a in algos],
                    name=CHANNEL_DISPLAY_NAMES[channel],
                    legendgroup=channel,
                    showlegend=col == 1,
                ),
                row=1,
                col=col,
            )
    figure.update_layout(
        barmode="stack", title="Communication composition", template="plotly_white"
    )
    _write_figure(figure, output_path)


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

    Exactly three possible traces -- CPU, RAM, GPU -- one bar per
    algorithm each. The GPU trace is included only when at least one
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
    figure = go.Figure()
    figure.add_trace(
        go.Bar(x=algo_labels, y=[cpu_by_algo[a] for a in algos], name="Mean CPU utilization (%)")
    )
    figure.add_trace(
        go.Bar(x=algo_labels, y=[rss_by_algo[a] for a in algos], name="Max RAM used (bytes)")
    )
    if has_gpu_data:
        figure.add_trace(
            go.Bar(
                x=algo_labels,
                y=[gpu_by_algo[a] for a in algos],
                name="Max GPU memory allocated (bytes)",
            )
        )
    figure.update_layout(
        barmode="group",
        title="Maximum observed resource use up to budget reached",
        template="plotly_white",
    )
    _write_figure(figure, output_path)


def plot_energy_and_emissions(
    runs_by_algorithm: dict[str, list[RunSummary]], *, output_path: Path
) -> None:
    """Whole-run cumulative energy/emissions (``codecarbon`` reports one
    total per run, not a time series), so unlike the trajectory and
    resource-usage plots this is never scoped to a specific budget's
    reached-checkpoint -- the same values are reported regardless of which
    budget folder this is written under.
    """
    figure = go.Figure()
    algos = sorted(runs_by_algorithm)
    algo_labels = [display_name_for_algorithm(a) for a in algos]
    energy = [
        sum((s.energy_kwh or 0.0) for s in runs_by_algorithm[a]) / max(len(runs_by_algorithm[a]), 1)
        for a in algos
    ]
    emissions = [
        sum((s.emissions_kgco2eq or 0.0) for s in runs_by_algorithm[a])
        / max(len(runs_by_algorithm[a]), 1)
        for a in algos
    ]
    figure.add_trace(go.Bar(x=algo_labels, y=energy, name="Mean energy (kWh)"))
    figure.add_trace(go.Bar(x=algo_labels, y=emissions, name="Mean CO2eq (kg)"))
    figure.update_layout(
        barmode="group", title="Energy and carbon-equivalent emissions", template="plotly_white"
    )
    _write_figure(figure, output_path)


def plot_confusion_matrix_heatmap(
    run_dir: Path, *, checkpoint_id: str, model_owner_id: str, output_path: Path
) -> None:
    confusion = read_csv(run_dir / "common" / "confusion_matrices.csv")
    rows = confusion[
        (confusion["checkpoint_id"] == checkpoint_id)
        & (confusion["model_owner_id"] == model_owner_id)
    ]
    if rows.empty:
        return
    row = rows.iloc[0]
    class_ids = json.loads(row["class_ids_json"])
    matrix = json.loads(row["matrix_json"])
    labels_by_id = _class_labels(run_dir)
    class_labels = [labels_by_id.get(c, str(c)) for c in class_ids]
    figure = go.Figure(
        data=go.Heatmap(
            z=matrix,
            x=class_labels,
            y=class_labels,
            colorscale="Blues",
            text=matrix,
            texttemplate="%{text}",
            textfont={"size": 12},
        )
    )
    figure.update_layout(
        title=(
            f"Confusion matrix: {subscript_label_for_owner(model_owner_id)} "
            f"(checkpoint {checkpoint_id})"
        ),
        xaxis_title="Predicted",
        yaxis_title="True",
        template="plotly_white",
    )
    _write_figure(figure, output_path)


def _per_class_f1(class_ids: list[int], matrix: list[list[int]]) -> list[float]:
    """F1 per class from a confusion matrix (rows=true, columns=predicted),
    with 0 for an undefined precision/recall/F1 denominator (design doc,
    "use 0 for an undefined ... denominator")."""
    scores = []
    for i, _class_id in enumerate(class_ids):
        tp = matrix[i][i]
        fp = sum(matrix[r][i] for r in range(len(class_ids))) - tp
        fn = sum(matrix[i][c] for c in range(len(class_ids))) - tp
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        scores.append(f1)
    return scores


def plot_per_class_f1(
    run_dir: Path, *, checkpoint_id: str, model_owner_id: str, output_path: Path
) -> None:
    """Per-class F1 derived from the stored confusion matrix (design doc,
    required plot 8, paired with :func:`plot_confusion_matrix_heatmap`)."""
    confusion = read_csv(run_dir / "common" / "confusion_matrices.csv")
    rows = confusion[
        (confusion["checkpoint_id"] == checkpoint_id)
        & (confusion["model_owner_id"] == model_owner_id)
    ]
    if rows.empty:
        return
    row = rows.iloc[0]
    class_ids = json.loads(row["class_ids_json"])
    matrix = json.loads(row["matrix_json"])
    f1_scores = _per_class_f1(class_ids, matrix)
    labels_by_id = _class_labels(run_dir)
    class_labels = [labels_by_id.get(c, str(c)) for c in class_ids]
    figure = go.Figure(data=go.Bar(x=class_labels, y=f1_scores))
    figure.update_layout(
        title=f"Per-class F1: {subscript_label_for_owner(model_owner_id)}",
        xaxis_title="Class",
        yaxis_title="F1",
        yaxis_range=[0, 1],
        template="plotly_white",
    )
    _write_figure(figure, output_path)


def plot_coalition_evolution(
    runs_by_algorithm: dict[str, list[RunSummary]], *, output_path: Path
) -> None:
    figure = go.Figure()
    has_data = False
    for algo_name in sorted(runs_by_algorithm):
        for summary in runs_by_algorithm[algo_name]:
            for agent_id, snapshots in summary.coalition_sizes.items():
                if not snapshots:
                    continue
                has_data = True
                figure.add_trace(
                    go.Scatter(
                        y=[intra for intra, _ in snapshots],
                        mode="lines+markers",
                        name=(
                            f"{display_name_for_algorithm(algo_name)}/"
                            f"{subscript_label_for_id(agent_id)}/seed{summary.seed}"
                        ),
                    )
                )
    if not has_data:
        return
    figure.update_layout(
        title="Intra-coalition size evolution",
        xaxis_title="Snapshot index",
        yaxis_title="Intra-coalition size",
        template="plotly_white",
    )
    _write_figure(figure, output_path)


def plot_neighbor_evolution(
    record_by_algorithm: dict[str, ExperimentRecord], *, output_path: Path
) -> None:
    """Active-neighbour-count evolution for topology-using algorithms (design
    doc, required plot 9, paired with :func:`plot_coalition_evolution`). In
    version 1 topology is static per run, so each agent typically has exactly
    one ``initial`` snapshot; the plot still reflects genuine changes if a
    future version introduces dynamic topology."""
    figure = go.Figure()
    has_data = False
    for algo_name in sorted(record_by_algorithm):
        record = record_by_algorithm[algo_name]
        for run in record.runs:
            neighbors = read_csv(run.run_dir / "common" / "neighbors.csv")
            if neighbors.empty:
                continue
            for agent_id, group in neighbors.groupby("agent_id"):
                sizes = [len(json.loads(v)) for v in group["neighbors_json"]]
                has_data = True
                figure.add_trace(
                    go.Scatter(
                        y=sizes,
                        mode="lines+markers",
                        name=(
                            f"{display_name_for_algorithm(algo_name)}/"
                            f"{subscript_label_for_id(agent_id)}/seed{run.seed}"
                        ),
                    )
                )
    if not has_data:
        return
    figure.update_layout(
        title="Active-neighbour count evolution",
        xaxis_title="Snapshot index",
        yaxis_title="Active neighbour count",
        template="plotly_white",
    )
    _write_figure(figure, output_path)
