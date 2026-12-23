"""Builds the required LaTeX tables for one comparison cell, plus the
per-study, per-budget final-results table."""

from __future__ import annotations

import statistics as pystats

from royalflushlab.analysis.aggregate import RunSummary
from royalflushlab.analysis.comparison_cell import (
    distribution_display_name,
    heterogeneity_sort_key,
)
from royalflushlab.analysis.latex import build_table, escape, format_mean_ci, format_mean_sd
from royalflushlab.analysis.metric_names import display_metric_name
from royalflushlab.analysis.statistics import summarize
from royalflushlab.registries.algorithms import (
    ALL_BUDGETS,
    display_name_for_algorithm,
    get_algorithm_info,
)


def _escaped_display_name(algo_name: str) -> str:
    return escape(display_name_for_algorithm(algo_name))


NOT_APPLICABLE = "not\\_applicable"


def _values(summaries: list[RunSummary], accessor: object) -> list[float]:
    values = []
    for summary in summaries:
        value = accessor(summary)  # type: ignore[operator]
        if value is not None:
            values.append(value)
    return values


def predictive_quality_table(
    cell_label: str,
    runs_by_algorithm: dict[str, list[RunSummary]],
    *,
    budget_name: str,
    group_name: str,
    analysis_seed: int,
) -> str:
    metric_names = ["f1_macro", "balanced_accuracy", "f1_weighted", "accuracy", "loss"]
    rows = []
    for algo_name in sorted(runs_by_algorithm):
        summaries = runs_by_algorithm[algo_name]
        row = [_escaped_display_name(algo_name)]
        for metric_name in metric_names:
            values = [
                s.test_metrics[metric_name] for s in summaries if metric_name in s.test_metrics
            ]
            if not values:
                row.append(NOT_APPLICABLE)
                continue
            summary = summarize(values, analysis_seed=analysis_seed)
            row.append(format_mean_sd(summary.mean, summary.sd, summary.n))
        rows.append(row)
    return build_table(
        caption=(
            f"Predictive quality (global test, when the {budget_name} budget was reached) "
            f"-- {group_name}, {cell_label}"
        ),
        label=f"tab:predictive-quality-{budget_name}-{group_name}-{cell_label}",
        column_names=["Algorithm", "F1 macro", "Balanced acc.", "F1 weighted", "Accuracy", "Loss"],
        rows=rows,
    )


def learning_speed_table(
    cell_label: str,
    runs_by_algorithm: dict[str, list[RunSummary]],
    *,
    budget_name: str,
    group_name: str,
    analysis_seed: int,
) -> str:
    """Mean of every evaluation up to the budget, kept apart from final quality."""
    rows = []
    for algo_name in sorted(runs_by_algorithm):
        row = [_escaped_display_name(algo_name)]
        for metric_name in ("f1_macro", "balanced_accuracy", "loss"):
            values = [
                s.test_metrics_interval_mean[metric_name]
                for s in runs_by_algorithm[algo_name]
                if metric_name in s.test_metrics_interval_mean
            ]
            row.append(
                format_mean_sd(*_mean_sd_n(values, analysis_seed)) if values else NOT_APPLICABLE
            )
        rows.append(row)
    return build_table(
        caption=(
            f"Learning speed (global test, mean of every evaluation up to the {budget_name} "
            f"budget; not final quality) -- {group_name}, {cell_label}"
        ),
        label=f"tab:learning-speed-{budget_name}-{group_name}-{cell_label}",
        column_names=["Algorithm", "F1 macro", "Balanced acc.", "Loss"],
        rows=rows,
    )


def agent_fairness_table(
    cell_label: str,
    runs_by_algorithm: dict[str, list[RunSummary]],
    *,
    budget_name: str,
    group_name: str,
    analysis_seed: int,
) -> str:
    rows = []
    for algo_name in sorted(runs_by_algorithm):
        summaries = runs_by_algorithm[algo_name]
        if summaries[0].aggregation != "agent_mean":
            rows.append(
                [
                    _escaped_display_name(algo_name),
                    NOT_APPLICABLE,
                    NOT_APPLICABLE,
                    NOT_APPLICABLE,
                    NOT_APPLICABLE,
                ]
            )
            continue

        mean_values = [
            s.test_metrics["f1_macro"] for s in summaries if "f1_macro" in s.test_metrics
        ]
        worst_values = []
        sd_values = []
        range_values = []
        for s in summaries:
            if not s.agent_test_f1_macro:
                continue
            agent_values = list(s.agent_test_f1_macro.values())
            worst_values.append(min(agent_values))
            if len(agent_values) > 1:
                import statistics as pystats

                sd_values.append(pystats.stdev(agent_values))
            range_values.append(max(agent_values) - min(agent_values))

        mean_summary = summarize(mean_values, analysis_seed=analysis_seed) if mean_values else None
        worst_summary = (
            summarize(worst_values, analysis_seed=analysis_seed) if worst_values else None
        )
        row = [
            _escaped_display_name(algo_name),
            format_mean_sd(mean_summary.mean, mean_summary.sd, mean_summary.n)
            if mean_summary
            else NOT_APPLICABLE,
            format_mean_sd(worst_summary.mean, worst_summary.sd, worst_summary.n)
            if worst_summary
            else NOT_APPLICABLE,
            f"{sum(sd_values) / len(sd_values):.4f}" if sd_values else NOT_APPLICABLE,
            f"{sum(range_values) / len(range_values):.4f}" if range_values else NOT_APPLICABLE,
        ]
        rows.append(row)
    return build_table(
        caption=(
            f"Agent fairness (global test, when the {budget_name} budget was reached) "
            f"-- {group_name}, {cell_label}"
        ),
        label=f"tab:agent-fairness-{budget_name}-{group_name}-{cell_label}",
        column_names=[
            "Algorithm",
            "Mean-agent F1",
            "Worst-agent F1",
            "Agent F1 SD",
            "Agent F1 range",
        ],
        rows=rows,
    )


def communication_efficiency_table(
    cell_label: str,
    runs_by_algorithm: dict[str, list[RunSummary]],
    *,
    budget_name: str,
    group_name: str,
    analysis_seed: int,
) -> str:
    rows = []
    for algo_name in sorted(runs_by_algorithm):
        summaries = runs_by_algorithm[algo_name]
        applicable = set(get_algorithm_info(algo_name).applicable_budgets) == set(ALL_BUDGETS)
        if not applicable:
            f1_values = [
                s.test_metrics["f1_macro"] for s in summaries if "f1_macro" in s.test_metrics
            ]
            f1_cell = (
                format_mean_sd(*_mean_sd_n(f1_values, analysis_seed))
                if f1_values
                else NOT_APPLICABLE
            )
            rows.append(
                [
                    _escaped_display_name(algo_name),
                    NOT_APPLICABLE,
                    NOT_APPLICABLE,
                    NOT_APPLICABLE,
                    NOT_APPLICABLE,
                    f1_cell,
                ]
            )
            continue

        message_counts = _values(summaries, lambda s: s.final_message_count)
        total_bytes = _values(summaries, lambda s: s.final_communication_bytes)
        model_bytes = _values(summaries, lambda s: s.model_bytes)
        control_bytes = _values(summaries, lambda s: s.control_bytes)
        f1_values = [s.test_metrics["f1_macro"] for s in summaries if "f1_macro" in s.test_metrics]

        row = [_escaped_display_name(algo_name)]
        for values in (message_counts, total_bytes, model_bytes, control_bytes, f1_values):
            row.append(
                format_mean_sd(*_mean_sd_n(values, analysis_seed)) if values else NOT_APPLICABLE
            )
        rows.append(row)
    return build_table(
        caption=(
            f"Communication efficiency (when the {budget_name} budget was reached) "
            f"-- {group_name}, {cell_label}"
        ),
        label=f"tab:communication-efficiency-{budget_name}-{group_name}-{cell_label}",
        column_names=[
            "Algorithm",
            "Messages",
            "Total bytes",
            "Model bytes",
            "Control bytes",
            "F1 macro",
        ],
        rows=rows,
    )


def runtime_sustainability_table(
    cell_label: str,
    runs_by_algorithm: dict[str, list[RunSummary]],
    *,
    budget_name: str,
    group_name: str,
    analysis_seed: int,
) -> str:
    rows = []
    for algo_name in sorted(runs_by_algorithm):
        summaries = runs_by_algorithm[algo_name]
        fields = [
            _values(summaries, lambda s: s.wall_time_seconds),
            _values(summaries, lambda s: s.algorithm_time_seconds),
            _values(summaries, lambda s: s.instrumentation_time_seconds),
            _values(summaries, lambda s: s.training_time_seconds),
            _values(summaries, lambda s: s.max_process_rss_bytes),
            _values(summaries, lambda s: s.max_gpu_memory_allocated_bytes),
            _values(summaries, lambda s: s.max_gpu_memory_reserved_bytes),
            _values(summaries, lambda s: s.energy_joules),
            _values(summaries, lambda s: s.emissions_mg),
        ]
        row = [_escaped_display_name(algo_name)]
        for values in fields:
            row.append(
                format_mean_sd(*_mean_sd_n(values, analysis_seed)) if values else NOT_APPLICABLE
            )
        rows.append(row)
    return build_table(
        caption=(
            f"Runtime and sustainability (at the {budget_name} checkpoint; energy/CO2eq "
            f"exclude evaluation) -- {group_name}, {cell_label}"
        ),
        label=f"tab:runtime-sustainability-{budget_name}-{group_name}-{cell_label}",
        column_names=[
            "Algorithm",
            "Wall time (s)",
            "Algorithm time (s)",
            "Instrumentation (s)",
            "Training time (s)",
            "Max RSS (bytes)",
            "Max GPU alloc. (bytes)",
            "Max GPU reserved (bytes)",
            "Energy (J)",
            "CO2eq (mg)",
        ],
        rows=rows,
    )


def _run_level_coalition_stats(summary: RunSummary) -> tuple[float, float, float] | None:
    """Reduce one run's per-agent, per-snapshot coalition sizes to one value each
    (mean intra size, mean out size, mean churn) -- the unit of analysis is one
    run seed, never an agent or a snapshot (design doc, "Unit of analysis")."""
    if not summary.coalition_sizes:
        return None
    intra_sizes = [
        intra for snapshots in summary.coalition_sizes.values() for intra, _ in snapshots
    ]
    out_sizes = [out for snapshots in summary.coalition_sizes.values() for _, out in snapshots]
    churns = [max(len(snapshots) - 1, 0) for snapshots in summary.coalition_sizes.values()]
    return (
        pystats.mean(intra_sizes) if intra_sizes else 0.0,
        pystats.mean(out_sizes) if out_sizes else 0.0,
        pystats.mean(churns) if churns else 0.0,
    )


def coalition_diagnostics_table(
    cell_label: str,
    runs_by_algorithm: dict[str, list[RunSummary]],
    *,
    budget_name: str,
    group_name: str,
    analysis_seed: int,
) -> str:
    rows = []
    for algo_name in sorted(runs_by_algorithm):
        summaries = runs_by_algorithm[algo_name]
        per_run = [stats for s in summaries if (stats := _run_level_coalition_stats(s)) is not None]
        if not per_run:
            continue
        intra_sizes = [r[0] for r in per_run]
        out_sizes = [r[1] for r in per_run]
        churn_counts = [r[2] for r in per_run]
        row = [_escaped_display_name(algo_name)]
        for values in (intra_sizes, out_sizes, churn_counts):
            row.append(
                format_mean_sd(*_mean_sd_n(values, analysis_seed)) if values else NOT_APPLICABLE
            )
        rows.append(row)
    if not rows:
        rows.append(["(no coalition algorithms in this cell)", "", "", ""])
    return build_table(
        caption=(
            f"Coalition diagnostics (up to the {budget_name} checkpoint) -- {group_name}, "
            f"{cell_label}"
        ),
        label=f"tab:coalition-diagnostics-{budget_name}-{group_name}-{cell_label}",
        column_names=["Algorithm", "Mean intra size", "Mean out size", "Coalition churn"],
        rows=rows,
    )


def final_results_table(
    study_label: str,
    values_by_algorithm: dict[str, dict[str, list[float]]],
    *,
    metric_name: str,
    budget_name: str,
    group_name: str,
    analysis_seed: int,
) -> str:
    """Rows: algorithms. Columns: one per data distribution, ordered least-
    to most-heterogeneous (IID, then Dirichlet by descending alpha), mean
    +/- 95% bootstrap CI across seeds, plus the performance drop from IID
    to the most heterogeneous distribution present. Distributions are
    never averaged together -- each cell is its own independent
    seed-level aggregation for that one distribution."""
    distributions = sorted(
        {d for algo_values in values_by_algorithm.values() for d in algo_values},
        key=heterogeneity_sort_key,
    )
    rows = []
    for algo_name in sorted(values_by_algorithm):
        row = [_escaped_display_name(algo_name)]
        mean_by_distribution: dict[str, float] = {}
        for distribution in distributions:
            values = values_by_algorithm[algo_name].get(distribution)
            if not values:
                row.append(NOT_APPLICABLE)
                continue
            summary = summarize(values, analysis_seed=analysis_seed)
            mean_by_distribution[distribution] = summary.mean
            row.append(format_mean_ci(summary.mean, summary.ci_low, summary.ci_high, summary.n))

        most_heterogeneous = distributions[-1] if distributions else None
        if (
            "iid" in mean_by_distribution
            and most_heterogeneous is not None
            and most_heterogeneous != "iid"
            and most_heterogeneous in mean_by_distribution
        ):
            drop = mean_by_distribution["iid"] - mean_by_distribution[most_heterogeneous]
            row.append(f"{drop:.4f}")
        else:
            row.append(NOT_APPLICABLE)
        rows.append(row)

    column_names = (
        ["Algorithm"]
        + [distribution_display_name(d) for d in distributions]
        + ["Drop (IID to most heterogeneous)"]
    )
    display_name = display_metric_name(metric_name)
    return build_table(
        caption=(
            f"Final results by distribution ({display_name}, at {budget_name} reached) "
            f"-- {group_name}, {study_label}"
        ),
        label=f"tab:final-results-{budget_name}-{group_name}-{metric_name}-{study_label}",
        column_names=column_names,
        rows=rows,
    )


def _mean_sd_n(values: list[float], analysis_seed: int) -> tuple[float, float | None, int]:
    summary = summarize(values, analysis_seed=analysis_seed)
    return summary.mean, summary.sd, summary.n
