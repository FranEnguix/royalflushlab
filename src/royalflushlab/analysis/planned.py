"""The comparisons that answer the study's questions, fixed in advance.

Each question has its own pairs of algorithms that differ in one thing, and its
own Holm correction:

- ``consensus_rule``: consensus weighted against consensus learning, for each
  way of choosing partners.
- ``partner_choice``: each coalition variant against the asynchronous algorithm
  of its family, and against its control with random partners.
- ``initial_training``: each control against the asynchronous algorithm, which
  has no initial training.

Differences are paired by seed. For the training budget, they are also taken at
25% and 50% of it, to show whether the ranking had settled.
"""

from __future__ import annotations

import statistics
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go

from royalflushlab.analysis.latex import build_table, escape
from royalflushlab.analysis.metric_names import display_metric_name
from royalflushlab.analysis.paired import (
    LOWER_IS_BETTER,
    MINIMUM_SEEDS,
    SIGNIFICANCE_LEVEL,
    format_p,
    paired_statistics,
    seed_warning,
)
from royalflushlab.analysis.plots import _algorithm_color_map, _write_figure
from royalflushlab.analysis.statistics import holm_adjust, paired_differences, summarize
from royalflushlab.registries.algorithms import ALGORITHM_FAMILIES, display_name_for_algorithm

PLANNED_METRICS: tuple[str, ...] = ("f1_macro", "worst_agent_f1_macro")
QUESTIONS: dict[str, str] = {
    "consensus_rule": "consensus weighted against consensus learning",
    "partner_choice": "choosing partners by model similarity",
    "initial_training": "the initial training alone, with random partners",
}
FULL_BUDGET = 1.0
POINT_COLORS = ("#E69F00", "#56B4E9", "#0072B2")

Scores = Mapping[str, Mapping[float, Mapping[int, Mapping[str, float]]]]
"""Algorithm -> fraction of the budget -> seed -> metric -> value."""


@dataclass(frozen=True)
class PlannedComparison:
    question: str
    first: str
    second: str
    fraction: float
    n_seeds: int
    mean_difference: float
    """First minus second."""
    ci_low: float
    ci_high: float
    rank_biserial: float
    wins: int
    ties: int
    losses: int
    p_value: float
    p_holm: float


def planned_pairs(present: Iterable[str]) -> dict[str, list[tuple[str, str]]]:
    """Question -> (first, second) for every pair whose two algorithms were run."""
    weighted_of = {
        learning: learning.replace("sacoal", "sacowal") for learning in ALGORITHM_FAMILIES["sacoal"]
    }
    pairs: dict[str, list[tuple[str, str]]] = {
        "consensus_rule": [
            ("cowl", "col"),
            ("acowl", "acol"),
            *((weighted, learning) for learning, weighted in weighted_of.items()),
        ],
        "partner_choice": [
            (variant, other)
            for family, asynchronous in (("sacoal", "acol"), ("sacowal", "acowl"))
            for variant in ALGORITHM_FAMILIES[family]
            for other in (asynchronous, f"random_{family}")
        ],
        "initial_training": [("random_sacoal", "acol"), ("random_sacowal", "acowl")],
    }
    available = set(present)
    return {
        question: [pair for pair in candidates if available.issuperset(pair)]
        for question, candidates in pairs.items()
    }


def _by_seed(scores: Scores, algorithm: str, fraction: float, metric: str) -> dict[int, float]:
    return {
        seed: metrics[metric]
        for seed, metrics in scores[algorithm].get(fraction, {}).items()
        if metric in metrics
    }


def compare_planned(
    scores: Scores,
    *,
    question: str,
    pairs: list[tuple[str, str]],
    metric_name: str,
    fractions: tuple[float, ...],
    analysis_seed: int,
) -> list[PlannedComparison]:
    """Every pair at every fraction. The Holm correction is over the pairs at one fraction."""
    result: list[PlannedComparison] = []
    for fraction in fractions:
        raw: list[PlannedComparison] = []
        for first, second in pairs:
            by_seed = paired_differences(
                _by_seed(scores, first, fraction, metric_name),
                _by_seed(scores, second, fraction, metric_name),
            )
            if len(by_seed) < MINIMUM_SEEDS:
                continue
            measured = paired_statistics(
                [by_seed[seed] for seed in sorted(by_seed)],
                lower_is_better=metric_name in LOWER_IS_BETTER,
                analysis_seed=analysis_seed,
            )
            raw.append(
                PlannedComparison(question, first, second, fraction, **measured, p_holm=1.0)  # type: ignore[arg-type]
            )
        adjusted = holm_adjust([c.p_value for c in raw])
        result.extend(replace(c, p_holm=p) for c, p in zip(raw, adjusted, strict=True))
    return result


def _pair_name(comparison: PlannedComparison) -> str:
    return (
        f"{display_name_for_algorithm(comparison.first)} vs "
        f"{display_name_for_algorithm(comparison.second)}"
    )


def planned_table(
    label: str, comparisons: list[PlannedComparison], *, metric_name: str, budget_name: str
) -> str:
    question = comparisons[0].question
    at_end = [c.n_seeds for c in comparisons if c.fraction == FULL_BUDGET]
    warning = seed_warning(at_end) if at_end else ""
    return build_table(
        caption=(
            f"Planned comparison: {QUESTIONS[question]} ({display_metric_name(metric_name)}, "
            f"higher is better, global test), {label}. First minus second, paired by seed, with "
            "an unadjusted 95% bootstrap CI. Exact two-sided Wilcoxon signed-rank test, "
            f"Holm-adjusted over the pairs at the same share of the {budget_name} budget. "
            f"The full budget is the main result.{warning}"
        ),
        label=f"tab:planned-{question}-{budget_name}-{metric_name}-{label}",
        column_names=[
            "First",
            "Second",
            "Budget used",
            "Mean difference",
            "Wins/ties/losses",
            "p",
            "p (Holm)",
            "Seeds",
        ],
        rows=[
            [
                escape(display_name_for_algorithm(c.first)),
                escape(display_name_for_algorithm(c.second)),
                escape(f"{c.fraction:.0%}"),
                f"{c.mean_difference:+.4f} [{c.ci_low:+.4f}, {c.ci_high:+.4f}]",
                f"{c.wins}/{c.ties}/{c.losses}",
                format_p(c.p_value).replace("<", "$<$"),
                format_p(c.p_holm).replace("<", "$<$"),
                str(c.n_seeds),
            ]
            for c in sorted(comparisons, key=lambda c: (_pair_name(c), c.fraction))
        ],
    )


def plot_planned(
    comparisons: list[PlannedComparison], *, metric_name: str, output_path: Path
) -> None:
    """Mean difference and 95% CI per pair, one color per share of the budget."""
    names = list(dict.fromkeys(_pair_name(c) for c in comparisons))
    fractions = sorted({c.fraction for c in comparisons})
    colors = dict(zip(fractions, POINT_COLORS[-len(fractions) :], strict=True))
    offsets = {f: 0.22 * (i - (len(fractions) - 1) / 2) for i, f in enumerate(fractions)}
    figure = go.Figure()
    for fraction in fractions:
        chosen = [c for c in comparisons if c.fraction == fraction]
        figure.add_trace(
            go.Scatter(
                x=[c.mean_difference for c in chosen],
                y=[names.index(_pair_name(c)) + offsets[fraction] for c in chosen],
                error_x={
                    "type": "data",
                    "symmetric": False,
                    "array": [c.ci_high - c.mean_difference for c in chosen],
                    "arrayminus": [c.mean_difference - c.ci_low for c in chosen],
                },
                mode="markers",
                marker={
                    "size": 10,
                    "color": colors[fraction],
                    "symbol": [
                        "circle" if c.p_holm < SIGNIFICANCE_LEVEL else "circle-open" for c in chosen
                    ],
                },
                name=f"{fraction:.0%} of the budget",
            )
        )
    figure.add_vline(x=0, line_dash="dash", line_color="gray")
    figure.update_layout(
        title=(
            f"Planned comparison: {QUESTIONS[comparisons[0].question]}"
            "<br><sup>Mean and 95% CI, paired by seed. Filled: significant (Holm p < 0.05)</sup>"
        ),
        template="plotly_white",
        xaxis_title=f"{display_metric_name(metric_name)} difference (right favors the first)",
        yaxis={
            "tickvals": list(range(len(names))),
            "ticktext": names,
            "autorange": "reversed",
            "automargin": True,
        },
        width=950,
        height=max(400, 220 + 60 * len(names)),
        legend={"orientation": "h", "y": 1.0, "yanchor": "bottom", "x": 0},
        margin={"t": 120},
    )
    _write_figure(figure, output_path)


def write_planned_comparisons(
    label: str,
    scores: Scores,
    *,
    fractions: tuple[float, ...],
    budget_name: str,
    analysis_seed: int,
    output_dir: Path,
) -> tuple[list[str], list[str]]:
    """One table and plot per question and metric, plus one CSV with every number.
    Returns the table paths (CSV included) and the plot paths."""
    tables: list[str] = []
    plots: list[str] = []
    rows: list[dict[str, object]] = []
    for question, pairs in planned_pairs(scores).items():
        for metric_name in PLANNED_METRICS:
            comparisons = compare_planned(
                scores,
                question=question,
                pairs=pairs,
                metric_name=metric_name,
                fractions=fractions,
                analysis_seed=analysis_seed,
            )
            if not comparisons:
                continue
            output_dir.mkdir(parents=True, exist_ok=True)
            stem = f"{label}__{question}__{metric_name}"
            table_path = output_dir / f"{stem}.tex"
            table_path.write_text(
                planned_table(label, comparisons, metric_name=metric_name, budget_name=budget_name),
                encoding="utf-8",
            )
            tables.append(str(table_path))
            plot_path = output_dir / f"{stem}.png"
            plot_planned(comparisons, metric_name=metric_name, output_path=plot_path)
            plots.append(str(plot_path))
            rows.extend({"metric_name": metric_name, **asdict(c)} for c in comparisons)
    if rows:
        csv_path = output_dir / f"{label}__planned.csv"
        pd.DataFrame(rows).to_csv(csv_path, index=False)
        tables.append(str(csv_path))
    return tables, plots


def _ranks(means: dict[str, float]) -> dict[str, int]:
    ordered = sorted(means, key=lambda name: -means[name])
    return {name: position for position, name in enumerate(ordered, start=1)}


def write_progress(
    label: str,
    scores: Scores,
    *,
    fractions: tuple[float, ...],
    budget_name: str,
    analysis_seed: int,
    output_dir: Path,
) -> tuple[list[str], list[str]]:
    """The score and rank of every algorithm at each share of the budget.
    Returns the table paths and the plot paths."""
    tables: list[str] = []
    plots: list[str] = []
    colors = _algorithm_color_map(list(scores))
    for metric_name in PLANNED_METRICS:
        values = {
            fraction: {
                algorithm: list(by_seed.values())
                for algorithm in scores
                if (by_seed := _by_seed(scores, algorithm, fraction, metric_name))
            }
            for fraction in fractions
        }
        if not values[FULL_BUDGET]:
            continue
        ranks = {
            f: _ranks({a: statistics.mean(v) for a, v in by_algorithm.items()})
            for f, by_algorithm in values.items()
        }
        rows = []
        figure = go.Figure()
        for algorithm in sorted(values[FULL_BUDGET], key=lambda a: ranks[FULL_BUDGET][a]):
            cells, xs, means, above, below = [], [], [], [], []
            for fraction in fractions:
                if algorithm not in values[fraction]:
                    cells.append("n/a")
                    continue
                summary = summarize(values[fraction][algorithm], analysis_seed=analysis_seed)
                cells.append(f"{summary.mean:.4f} ({ranks[fraction][algorithm]})")
                xs.append(f"{fraction:.0%}")
                means.append(summary.mean)
                above.append((summary.ci_high or summary.mean) - summary.mean)
                below.append(summary.mean - (summary.ci_low or summary.mean))
            rows.append([escape(display_name_for_algorithm(algorithm)), *cells])
            figure.add_trace(
                go.Scatter(
                    x=xs,
                    y=means,
                    error_y={
                        "type": "data",
                        "symmetric": False,
                        "array": above,
                        "arrayminus": below,
                    },
                    mode="lines+markers",
                    line={"color": colors[algorithm]},
                    name=display_name_for_algorithm(algorithm),
                )
            )
        metric = display_metric_name(metric_name)
        figure.update_layout(
            title=f"{metric} at each share of the training budget, mean and 95% CI",
            template="plotly_white",
            width=900,
            height=max(500, 160 + 24 * len(rows)),
            yaxis_title=metric,
        )
        figure.update_xaxes(
            type="category",
            title_text="Training budget used",
            categoryorder="array",
            categoryarray=[f"{f:.0%}" for f in fractions],
        )
        output_dir.mkdir(parents=True, exist_ok=True)
        stem = f"{label}__{metric_name}_by_progress"
        table_path = output_dir / f"{stem}.tex"
        table_path.write_text(
            build_table(
                caption=(
                    f"{metric} (global test) when each share of the {budget_name} budget was used, "
                    f"mean over seeds, with the rank in parentheses, {label}. A ranking that "
                    "changes between columns had not settled."
                ),
                label=f"tab:progress-{budget_name}-{metric_name}-{label}",
                column_names=["Algorithm", *(escape(f"{f:.0%}") for f in fractions)],
                rows=rows,
            ),
            encoding="utf-8",
        )
        tables.append(str(table_path))
        plot_path = output_dir / f"{stem}.png"
        _write_figure(figure, plot_path)
        plots.append(str(plot_path))
    return tables, plots
