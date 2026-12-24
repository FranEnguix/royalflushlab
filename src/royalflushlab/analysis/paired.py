"""Seed-by-seed comparison of reference algorithms with every other one.

Seeds are the independent unit. The same seed gives every algorithm the same
data split and partition, so differences are taken within a seed. All the
comparisons in one table (one cell, budget, metric, and measure) are one
family for the Holm correction.

Two measures are reported. ``at_budget`` is the score when the budget was
reached, and is the main result. ``interval_mean`` averages every evaluation up
to that point, as a measure of learning speed. It rewards fast early learning,
but it also depends on how often an algorithm is evaluated and on work done
before its next evaluation, such as a semantic bootstrap.
"""

from __future__ import annotations

import itertools
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go

from royalflushlab.analysis.aggregate import RunSummary
from royalflushlab.analysis.latex import build_table, escape
from royalflushlab.analysis.metric_names import display_metric_name
from royalflushlab.analysis.plots import _write_figure
from royalflushlab.analysis.statistics import (
    DIFFERENCE_DECIMALS,
    holm_adjust,
    paired_differences,
    paired_wilcoxon,
    rank_biserial,
    summarize,
)
from royalflushlab.registries.algorithms import display_name_for_algorithm

PAIRED_METRICS: tuple[str, ...] = ("f1_macro", "balanced_accuracy", "loss")
AGENT_METRICS: tuple[str, ...] = ("worst_agent_f1_macro", "agent_f1_macro_sd", "model_distance")
MEASURES: dict[str, str] = {
    "at_budget": "score when the budget was reached",
    "interval_mean": "learning speed: mean of every evaluation up to the budget",
}
COMPARISONS: tuple[tuple[str, str], ...] = (
    *itertools.product(MEASURES, PAIRED_METRICS),
    *(("at_budget", metric_name) for metric_name in AGENT_METRICS),
)
"""(measure, metric) of every table."""
LOWER_IS_BETTER = frozenset({"loss", "agent_f1_macro_sd"})
NO_BETTER_DIRECTION = frozenset({"model_distance"})
SIGNIFICANCE_LEVEL = 0.05
MINIMUM_SEEDS = 2


@dataclass(frozen=True)
class PairedComparison:
    reference: str
    other: str
    n_seeds: int
    mean_difference: float
    """Reference minus other, in the metric's own unit."""
    ci_low: float
    ci_high: float
    rank_biserial: float
    wins: int
    """Seeds where the reference is better, whichever direction that is. For a
    metric without a better direction, seeds where the reference is higher."""
    ties: int
    losses: int
    p_value: float
    p_holm: float


def paired_statistics(
    differences: list[float], *, lower_is_better: bool, analysis_seed: int
) -> dict[str, float | int]:
    """Every statistic of one paired comparison except the adjusted p-value."""
    rounded = [round(d, DIFFERENCE_DECIMALS) for d in differences]
    summary = summarize(rounded, analysis_seed=analysis_seed)
    assert summary.ci_low is not None and summary.ci_high is not None
    gains = [-d if lower_is_better else d for d in rounded]
    return {
        "n_seeds": len(rounded),
        "mean_difference": summary.mean,
        "ci_low": summary.ci_low,
        "ci_high": summary.ci_high,
        "rank_biserial": rank_biserial(rounded),
        "wins": sum(g > 0 for g in gains),
        "ties": sum(g == 0 for g in gains),
        "losses": sum(g < 0 for g in gains),
        "p_value": paired_wilcoxon(rounded),
    }


def compare_paired(
    values_by_algorithm: dict[str, dict[int, float]],
    *,
    references: list[str],
    lower_is_better: bool,
    analysis_seed: int,
) -> list[PairedComparison]:
    """Compare each reference with every other algorithm (algorithm -> seed ->
    value). A pair of references is compared once; pairs sharing fewer than
    ``MINIMUM_SEEDS`` seeds are left out."""
    raw: list[PairedComparison] = []
    done: set[frozenset[str]] = set()
    for reference in references:
        for other in values_by_algorithm:
            pair = frozenset({reference, other})
            if reference not in values_by_algorithm or len(pair) < 2 or pair in done:
                continue
            done.add(pair)
            by_seed = paired_differences(values_by_algorithm[reference], values_by_algorithm[other])
            if len(by_seed) < MINIMUM_SEEDS:
                continue
            statistics = paired_statistics(
                [by_seed[s] for s in sorted(by_seed)],
                lower_is_better=lower_is_better,
                analysis_seed=analysis_seed,
            )
            raw.append(PairedComparison(reference, other, **statistics, p_holm=1.0))  # type: ignore[arg-type]
    adjusted = holm_adjust([c.p_value for c in raw])
    return [
        PairedComparison(**{**asdict(c), "p_holm": p}) for c, p in zip(raw, adjusted, strict=True)
    ]


def smallest_reachable_p(seed_counts: list[int]) -> float:
    """The lowest Holm-adjusted p that comparisons with these seed counts allow
    for the strongest result: an exact Wilcoxon test cannot go below 2 / 2^n."""
    return min(1.0, float(len(seed_counts) * 2.0 ** (1 - max(seed_counts))))


def format_p(p: float) -> str:
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def direction_note(metric_name: str) -> str:
    if metric_name in NO_BETTER_DIRECTION:
        return "neither direction is better"
    return f"{'lower' if metric_name in LOWER_IS_BETTER else 'higher'} is better"


def seed_warning(seed_counts: list[int]) -> str:
    reachable = smallest_reachable_p(seed_counts)
    if reachable < SIGNIFICANCE_LEVEL:
        return ""
    return (
        f" Too few seeds: the smallest adjusted p possible here is {format_p(reachable)}, "
        "so no difference can be significant at 0.05."
    )


def paired_table(
    cell_label: str,
    comparisons: list[PairedComparison],
    *,
    metric_name: str,
    budget_name: str,
    measure: str,
) -> str:
    rows = [
        [
            escape(display_name_for_algorithm(c.reference)),
            escape(display_name_for_algorithm(c.other)),
            f"{c.mean_difference:+.4f} [{c.ci_low:+.4f}, {c.ci_high:+.4f}]",
            f"{c.rank_biserial:+.2f}",
            f"{c.wins}/{c.ties}/{c.losses}",
            format_p(c.p_value).replace("<", "$<$"),
            format_p(c.p_holm).replace("<", "$<$"),
            str(c.n_seeds),
        ]
        for c in comparisons
    ]
    return build_table(
        caption=(
            f"Paired differences by seed ({display_metric_name(metric_name)}, "
            f"{direction_note(metric_name)}, global test, {MEASURES[measure]}, {budget_name} "
            f"budget), {cell_label}. "
            "Reference minus other, with an unadjusted 95% bootstrap CI. Exact two-sided Wilcoxon "
            f"signed-rank test, Holm-adjusted over the {len(comparisons)} comparisons in this "
            f"table.{seed_warning([c.n_seeds for c in comparisons])}"
        ),
        label=f"tab:paired-{budget_name}-{metric_name}-{measure}-{cell_label}",
        column_names=[
            "Reference",
            "Other",
            "Mean difference",
            "Rank-biserial r",
            "Wins/ties/losses",
            "p",
            "p (Holm)",
            "Seeds",
        ],
        rows=rows,
    )


def plot_paired_differences(
    comparisons: list[PairedComparison], *, metric_name: str, measure: str, output_path: Path
) -> None:
    """Mean difference and 95% CI per comparison. Filled markers are
    significant after the Holm correction."""
    figure = go.Figure()
    labels = [
        f"{display_name_for_algorithm(c.reference)} vs {display_name_for_algorithm(c.other)}"
        for c in comparisons
    ]
    for significant, name, symbol in (
        (True, "Significant (Holm p < 0.05)", "circle"),
        (False, "Not significant", "circle-open"),
    ):
        chosen = [
            (label, c)
            for label, c in zip(labels, comparisons, strict=True)
            if (c.p_holm < SIGNIFICANCE_LEVEL) == significant
        ]
        figure.add_trace(
            go.Scatter(
                # An empty series still needs a point to appear in the legend.
                x=[c.mean_difference for _, c in chosen] if chosen else [None],
                y=[label for label, _ in chosen] if chosen else [None],
                error_x={
                    "type": "data",
                    "symmetric": False,
                    "array": [c.ci_high - c.mean_difference for _, c in chosen],
                    "arrayminus": [c.mean_difference - c.ci_low for _, c in chosen],
                },
                mode="markers",
                marker={"symbol": symbol, "size": 10, "color": "#636EFA"},
                name=name,
                showlegend=True,
            )
        )
    better = "left" if metric_name in LOWER_IS_BETTER else "right"
    note = (
        "right: the first is higher"
        if metric_name in NO_BETTER_DIRECTION
        else f"{better} favors the first"
    )
    figure.add_vline(x=0, line_dash="dash", line_color="gray")
    figure.update_layout(
        title=(
            "Paired difference by seed, mean and 95% CI"
            f"<br><sup>{MEASURES[measure].capitalize()}</sup>"
        ),
        xaxis_title=f"{display_metric_name(metric_name)} difference ({note})",
        yaxis={
            # Without the type, an empty first series makes Plotly pick a numeric axis.
            "type": "category",
            "categoryorder": "array",
            "categoryarray": labels[::-1],
            "automargin": True,
        },
        width=900,
        height=max(400, 180 + 28 * len(comparisons)),
        legend={"orientation": "h", "y": 1.02, "yanchor": "bottom", "x": 0},
        margin={"t": 110},
    )
    _write_figure(figure, output_path)


def _scores(summary: RunSummary, measure: str) -> dict[str, float]:
    if measure == "at_budget":
        return {**summary.test_metrics, **summary.agent_measures}
    return summary.test_metrics_interval_mean


def write_paired_comparisons(
    label: str,
    budget_runs: dict[str, list[RunSummary]],
    *,
    references: list[str],
    budget_name: str,
    analysis_seed: int,
    output_dir: Path,
) -> tuple[list[str], list[str]]:
    """Write one table and plot per measure and metric, plus one CSV with every number.
    Returns the table paths (CSV included) and the plot paths."""
    tables: list[str] = []
    plots: list[str] = []
    csv_rows: list[dict[str, object]] = []
    for measure, metric_name in COMPARISONS:
        values = {
            algorithm: {
                s.seed: _scores(s, measure)[metric_name]
                for s in summaries
                if metric_name in _scores(s, measure)
            }
            for algorithm, summaries in budget_runs.items()
        }
        comparisons = compare_paired(
            values,
            references=references,
            lower_is_better=metric_name in LOWER_IS_BETTER,
            analysis_seed=analysis_seed,
        )
        if not comparisons:
            continue
        output_dir.mkdir(parents=True, exist_ok=True)
        table_path = output_dir / f"{label}__{metric_name}_{measure}_paired.tex"
        table_path.write_text(
            paired_table(
                label,
                comparisons,
                metric_name=metric_name,
                budget_name=budget_name,
                measure=measure,
            ),
            encoding="utf-8",
        )
        tables.append(str(table_path))
        plot_path = output_dir / f"{label}__{metric_name}_{measure}_paired.png"
        plot_paired_differences(
            comparisons, metric_name=metric_name, measure=measure, output_path=plot_path
        )
        plots.append(str(plot_path))
        csv_rows.extend(
            {"measure": measure, "metric_name": metric_name, **asdict(c)} for c in comparisons
        )
    if csv_rows:
        csv_path = output_dir / f"{label}__paired.csv"
        pd.DataFrame(csv_rows).to_csv(csv_path, index=False)
        tables.append(str(csv_path))
    return tables, plots
