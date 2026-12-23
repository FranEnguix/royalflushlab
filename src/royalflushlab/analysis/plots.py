"""Builds the required plots for one comparison cell using plotly/kaleido."""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

import plotly.graph_objects as go

from royalflushlab.analysis.aggregate import RunSummary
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
from royalflushlab.topology.naming import subscript_label_for_owner


def _write_figure(figure: go.Figure, output_path: Path) -> None:
    """Writes the static PNG (used everywhere else, e.g. the manifest) and an
    interactive HTML alongside it, at the same path with a ``.html`` suffix."""
    # Plotly's default gap between legend groups cuts off long legends.
    figure.update_layout(legend={"tracegroupgap": 0})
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
    colors = _algorithm_color_map(list(record_by_algorithm))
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
            _add_mean_sd_band(
                figure,
                points,
                name=display_name_for_algorithm(algo_name),
                color=colors[algo_name],
                legendgroup=algo_name,
            )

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
    colors = _algorithm_color_map(list(record_by_algorithm))
    for algo_name in sorted(record_by_algorithm):
        record = record_by_algorithm[algo_name]
        run_dirs = [r.run_dir for r in record.runs]
        round_kind = f"{get_algorithm_info(algo_name).round_kind}_round"
        points = round_duration_trajectory(run_dirs, round_kind=round_kind)
        if points:
            _add_mean_sd_band(
                figure,
                points,
                name=display_name_for_algorithm(algo_name),
                color=colors[algo_name],
                legendgroup=algo_name,
            )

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
    colors = _algorithm_color_map(list(points_by_algo))
    for algo_name, (xs, ys, errors) in points_by_algo.items():
        figure.add_trace(
            go.Scatter(
                x=xs,
                y=ys,
                error_y={"type": "data", "array": errors},
                mode="lines+markers",
                line={"color": colors[algo_name]},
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
    colors = _algorithm_color_map(list(points_by_algo))
    for algo_name, (xs, ys, errors) in points_by_algo.items():
        figure.add_trace(
            go.Scatter(
                x=xs,
                y=ys,
                error_y={"type": "data", "array": errors},
                mode="markers",
                marker={"size": 10, "color": colors[algo_name]},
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
    colors = _algorithm_color_map(list(runs_by_algorithm))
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
                go.Box(
                    y=values,
                    name=display_name_for_algorithm(algo_name),
                    boxpoints="all",
                    marker={"color": colors[algo_name]},
                )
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
    colors = _algorithm_color_map(list(runs_by_algorithm))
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
                marker={"color": colors[algo_name]},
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

CONTROL_CHANNELS = ("epsilon", "degree")

CHANNEL_COLORS = {"epsilon": "#636EFA", "degree": "#EF553B", "model": "#00CC96"}

PANEL_FIGURE_WIDTH = 1100
"""Pixels. Two side-by-side bar panels need more than plotly's default 700 to
label every algorithm."""

CONTROL_PANEL_WIDTH = 400
"""Extra pixels for the optional control-message panel."""


def _payload_channel(payload_type: str) -> str:
    """Buckets a raw ``messages.csv``/``model_sizes.csv`` ``type`` value into
    one of exactly three channels: the two small control-payload types used
    by the CoL/CowL families, and "model" for everything else -- every
    topic that carries the actual model parameters (``consensus_exchange``,
    ``server_broadcast``, ``client_update``, ``initial_model_distribution``,
    ``semantic_bootstrap``, ...) collapses into this one channel, since the
    payload ``type`` for all of them is the model architecture identifier."""
    if payload_type in CONTROL_CHANNELS:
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


def _add_control_message_panel(
    figure: go.Figure,
    counts_by_algo: dict[str, dict[str, float]],
    *,
    algos: list[str],
    max_count: float,
    col: int,
) -> None:
    for channel in CONTROL_CHANNELS:
        # Zero has no position on a log axis, so an unused channel is left out.
        counts = [counts_by_algo[a].get(channel) or None for a in algos]
        figure.add_trace(
            go.Bar(
                x=[display_name_for_algorithm(a) for a in algos],
                y=counts,
                text=[f"{count:.0f}" if count else "" for count in counts],
                textposition="outside",
                textangle=-90,
                textfont={"size": 11},
                constraintext="none",  # otherwise longer counts shrink to the bar width
                name=CHANNEL_DISPLAY_NAMES[channel],
                legendgroup=channel,
                marker={"color": CHANNEL_COLORS[channel]},
                showlegend=False,
            ),
            row=1,
            col=col,
        )
    # Log axis ranges are powers of ten: start below 1 so one message is
    # visible, and leave room above the tallest bar for its label.
    figure.update_yaxes(type="log", range=[-0.3, math.log10(max_count) + 0.7], dtick=1, col=col)


def plot_message_composition(
    record_by_algorithm: dict[str, ExperimentRecord], *, output_path: Path
) -> None:
    """Message and raw-byte composition by channel: epsilon (CoL-family
    control messages), degree (CowL-family control messages), and model
    exchange (every topic that carries the model parameters themselves --
    consensus exchange, server broadcast, client update, initial model
    distribution, semantic bootstrap, ...), as side-by-side panels (design
    doc, required plot 5). A third, log-scale panel repeats the control
    message counts alone: degrees are sent once per run, so their segment is
    too thin to see next to thousands of model messages. It is left out when
    no algorithm sends control messages."""
    from plotly.subplots import make_subplots

    algos = sorted(record_by_algorithm)
    algo_labels = [display_name_for_algorithm(a) for a in algos]
    bytes_by_algo, counts_by_algo = _message_composition_totals(record_by_algorithm)

    max_control_count = max(
        (counts_by_algo[a].get(channel, 0.0) for a in algos for channel in CONTROL_CHANNELS),
        default=0.0,
    )
    has_control_messages = max_control_count > 0

    titles = ["Bytes by channel", "Messages by channel"]
    if has_control_messages:
        titles.append("Control messages (log scale)")
    figure = make_subplots(rows=1, cols=len(titles), subplot_titles=titles)
    panels = ((bytes_by_algo, 1), (counts_by_algo, 2))
    for totals_by_algo, col in panels:
        for channel in ("epsilon", "degree", "model"):
            figure.add_trace(
                go.Bar(
                    x=algo_labels,
                    y=[totals_by_algo[a].get(channel, 0.0) for a in algos],
                    name=CHANNEL_DISPLAY_NAMES[channel],
                    legendgroup=channel,
                    marker={"color": CHANNEL_COLORS[channel]},
                    showlegend=col == 1,
                ),
                row=1,
                col=col,
            )
    if has_control_messages:
        _add_control_message_panel(
            figure, counts_by_algo, algos=algos, max_count=max_control_count, col=len(titles)
        )
    figure.update_layout(
        barmode="stack",
        title="Communication composition",
        template="plotly_white",
        width=PANEL_FIGURE_WIDTH + (CONTROL_PANEL_WIDTH if has_control_messages else 0),
    )
    figure.update_xaxes(dtick=1)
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


def _seed_mean_trajectory(sizes_by_seed: list[dict[str, list[int]]]) -> list[TrajectoryPoint]:
    """Mean size at each snapshot index. ``sizes_by_seed`` holds one
    ``agent_id -> sizes`` mapping per run: agents are averaged within their
    run first, so mean and SD treat the seed as the independent unit. An
    agent (or run) with fewer snapshots drops out of later indices."""
    series_by_seed = [[s for s in sizes.values() if s] for sizes in sizes_by_seed]
    length = max((len(s) for series in series_by_seed for s in series), default=0)
    points: list[TrajectoryPoint] = []
    for index in range(length):
        at_index = [[s[index] for s in series if index < len(s)] for series in series_by_seed]
        seed_means = [statistics.mean(values) for values in at_index if values]
        points.append(
            TrajectoryPoint(
                x=float(index),
                n=len(seed_means),
                mean=statistics.mean(seed_means),
                sd=statistics.stdev(seed_means) if len(seed_means) > 1 else None,
                median=statistics.median(seed_means),
            )
        )
    return points


def _plot_size_evolution(
    sizes_by_algorithm: dict[str, list[dict[str, list[int]]]],
    *,
    title: str,
    y_title: str,
    output_path: Path,
) -> None:
    figure = go.Figure()
    colors = _algorithm_color_map(list(sizes_by_algorithm))
    for algo_name in sorted(sizes_by_algorithm):
        points = _seed_mean_trajectory(sizes_by_algorithm[algo_name])
        if points:
            _add_mean_sd_band(
                figure,
                points,
                name=display_name_for_algorithm(algo_name),
                color=colors[algo_name],
                legendgroup=algo_name,
            )
    if not figure.data:
        return
    figure.update_layout(
        title=title,
        xaxis_title="Snapshot index",
        yaxis_title=y_title,
        template="plotly_white",
        showlegend=True,
    )
    _write_figure(figure, output_path)


def plot_coalition_evolution(
    runs_by_algorithm: dict[str, list[RunSummary]], *, output_path: Path
) -> None:
    """Mean intra-coalition size per algorithm, one line each."""
    sizes_by_algorithm = {
        algo_name: [
            {
                agent_id: [intra for intra, _ in sizes]
                for agent_id, sizes in s.coalition_sizes.items()
            }
            for s in summaries
        ]
        for algo_name, summaries in runs_by_algorithm.items()
        if any(s.coalition_sizes for s in summaries)
    }
    _plot_size_evolution(
        sizes_by_algorithm,
        title="Mean intra-coalition size evolution",
        y_title="Mean intra-coalition size",
        output_path=output_path,
    )


def plot_neighbor_evolution(
    record_by_algorithm: dict[str, ExperimentRecord], *, output_path: Path
) -> None:
    """Mean active-neighbour count per algorithm (design doc, required plot 9,
    paired with :func:`plot_coalition_evolution`). Writes nothing when no
    agent's neighbour set ever changes, which is always the case for version
    1's static topologies: there is no evolution to show."""
    sizes_by_algorithm: dict[str, list[dict[str, list[int]]]] = {}
    for algo_name, record in record_by_algorithm.items():
        sizes_by_seed = []
        for run in record.runs:
            neighbors = read_csv(run.run_dir / "common" / "neighbors.csv")
            if neighbors.empty:
                continue
            sizes_by_seed.append(
                {
                    str(agent_id): [len(json.loads(v)) for v in group["neighbors_json"]]
                    for agent_id, group in neighbors.groupby("agent_id")
                }
            )
        if sizes_by_seed:
            sizes_by_algorithm[algo_name] = sizes_by_seed

    topology_changes = any(
        len(sizes) > 1
        for sizes_by_seed in sizes_by_algorithm.values()
        for sizes_by_agent in sizes_by_seed
        for sizes in sizes_by_agent.values()
    )
    if not topology_changes:
        return
    _plot_size_evolution(
        sizes_by_algorithm,
        title="Mean active-neighbour count evolution",
        y_title="Mean active-neighbour count",
        output_path=output_path,
    )
