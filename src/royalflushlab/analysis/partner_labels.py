"""Whether coalition algorithms choose neighbors with more similar labels.

The distance between two agents is the total variation distance between the
label shares of their training data: 0 when they are the same, 1 when they have
no label in common. For each agent, the neighbors in its coalition are compared
with its other neighbors. The unit of analysis is one run seed.
"""

from __future__ import annotations

import json
import statistics
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go

from royalflushlab.analysis.csv_reader import read_csv
from royalflushlab.analysis.latex import build_table, escape
from royalflushlab.analysis.paired import (
    MINIMUM_SEEDS,
    format_p,
    paired_statistics,
    seed_warning,
)
from royalflushlab.analysis.plots import _write_figure
from royalflushlab.analysis.statistics import holm_adjust
from royalflushlab.registries.algorithms import display_name_for_algorithm


@dataclass(frozen=True)
class PartnerLabels:
    in_coalition: float
    """Mean label distance to the neighbors in the coalition."""
    other_neighbors: float


@dataclass(frozen=True)
class PartnerLabelResult:
    algorithm: str
    n_seeds: int
    in_coalition: float
    other_neighbors: float
    mean_difference: float
    """In the coalition minus the rest: negative when partners are more alike."""
    ci_low: float
    ci_high: float
    p_value: float
    p_holm: float


def _label_shares(run_dir: Path) -> pd.DataFrame:
    partition = read_csv(run_dir / "common" / "data_partition.csv")
    train = partition[(partition["split"] == "train") & (partition["partition_scope"] == "agent")]
    counts = train.pivot_table(
        index="agent_id", columns="class_id", values="num_samples", aggfunc="sum", fill_value=0
    )
    return counts.div(counts.sum(axis=1), axis=0)


def partner_labels(run_dir: Path, *, cutoff_seconds: float) -> PartnerLabels | None:
    """Averages for one run up to ``cutoff_seconds`` of algorithm time.

    A coalition counts for as long as the agent kept it, because only changes
    are recorded. ``None`` when no agent ever had neighbors on both sides, as
    when every neighbor is in the coalition.
    """
    path = run_dir / "coalition" / "coalitions.csv"
    if not path.exists():
        return None
    coalitions = read_csv(path)
    coalitions = coalitions[coalitions["algorithm_elapsed_seconds"] <= cutoff_seconds]
    if coalitions.empty:
        return None
    shares = _label_shares(run_dir)

    def distance(agent: str, others: list[str]) -> float:
        return statistics.mean(
            0.5 * float((shares.loc[agent] - shares.loc[other]).abs().sum()) for other in others
        )

    chosen, rest, weights = [], [], []
    for agent_id, group in coalitions.groupby("agent_id"):
        starts = [float(v) for v in group["algorithm_elapsed_seconds"]]
        ends = [*starts[1:], cutoff_seconds]
        sides = zip(
            group["intra_coalition_agents_json"], group["out_coalition_agents_json"], strict=True
        )
        for (intra_json, out_json), start, end in zip(sides, starts, ends, strict=True):
            intra, out = json.loads(intra_json), json.loads(out_json)
            if not intra or not out or end <= start:
                continue
            chosen.append(distance(str(agent_id), intra))
            rest.append(distance(str(agent_id), out))
            weights.append(end - start)
    if not weights:
        return None
    return PartnerLabels(
        in_coalition=statistics.fmean(chosen, weights),
        other_neighbors=statistics.fmean(rest, weights),
    )


def compare_partner_labels(
    by_algorithm: dict[str, dict[int, PartnerLabels]], *, analysis_seed: int
) -> list[PartnerLabelResult]:
    raw: list[PartnerLabelResult] = []
    for algorithm, by_seed in sorted(by_algorithm.items()):
        if len(by_seed) < MINIMUM_SEEDS:
            continue
        runs = [by_seed[seed] for seed in sorted(by_seed)]
        measured = paired_statistics(
            [r.in_coalition - r.other_neighbors for r in runs],
            lower_is_better=False,
            analysis_seed=analysis_seed,
        )
        raw.append(
            PartnerLabelResult(
                algorithm=algorithm,
                n_seeds=len(runs),
                in_coalition=statistics.mean(r.in_coalition for r in runs),
                other_neighbors=statistics.mean(r.other_neighbors for r in runs),
                mean_difference=float(measured["mean_difference"]),
                ci_low=float(measured["ci_low"]),
                ci_high=float(measured["ci_high"]),
                p_value=float(measured["p_value"]),
                p_holm=1.0,
            )
        )
    adjusted = holm_adjust([r.p_value for r in raw])
    return [replace(r, p_holm=p) for r, p in zip(raw, adjusted, strict=True)]


def _table(label: str, results: list[PartnerLabelResult], *, budget_name: str) -> str:
    return build_table(
        caption=(
            "Label distance between an agent and its neighbors (total variation, 0 is the same "
            f"label mix and 1 no label in common), up to the {budget_name} budget, {label}. A "
            "negative difference means that the coalition has more similar labels than the other "
            "neighbors. Unadjusted 95% bootstrap CI over seeds; exact two-sided Wilcoxon "
            f"signed-rank test, Holm-adjusted over the {len(results)} algorithms in this table."
            f"{seed_warning([r.n_seeds for r in results])}"
        ),
        label=f"tab:partner-labels-{budget_name}-{label}",
        column_names=[
            "Algorithm",
            "In the coalition",
            "Other neighbors",
            "Difference",
            "p",
            "p (Holm)",
            "Seeds",
        ],
        rows=[
            [
                escape(display_name_for_algorithm(r.algorithm)),
                f"{r.in_coalition:.4f}",
                f"{r.other_neighbors:.4f}",
                f"{r.mean_difference:+.4f} [{r.ci_low:+.4f}, {r.ci_high:+.4f}]",
                format_p(r.p_value).replace("<", "$<$"),
                format_p(r.p_holm).replace("<", "$<$"),
                str(r.n_seeds),
            ]
            for r in results
        ],
    )


def _plot(results: list[PartnerLabelResult], output_path: Path) -> None:
    names = [display_name_for_algorithm(r.algorithm) for r in results]
    figure = go.Figure(
        [
            go.Bar(
                x=names,
                y=[r.in_coalition for r in results],
                name="In the coalition",
                marker_color="#0072B2",
            ),
            go.Bar(
                x=names,
                y=[r.other_neighbors for r in results],
                name="Other neighbors",
                marker_color="#BBBBBB",
            ),
        ]
    )
    figure.update_layout(
        title="Label distance to neighbors, mean over seeds<br><sup>0: same label mix. "
        "1: no label in common</sup>",
        template="plotly_white",
        barmode="group",
        yaxis={"title": "Label distance", "range": [0, 1]},
        width=max(700, 200 + 110 * len(results)),
    )
    _write_figure(figure, output_path)


def write_partner_labels(
    label: str,
    by_algorithm: dict[str, dict[int, PartnerLabels]],
    *,
    budget_name: str,
    analysis_seed: int,
    output_dir: Path,
) -> tuple[list[str], list[str]]:
    """Returns the table paths (CSV included) and the plot paths."""
    results = compare_partner_labels(by_algorithm, analysis_seed=analysis_seed)
    if not results:
        return [], []
    output_dir.mkdir(parents=True, exist_ok=True)
    table_path = output_dir / f"{label}__partner_labels.tex"
    table_path.write_text(_table(label, results, budget_name=budget_name), encoding="utf-8")
    csv_path = output_dir / f"{label}__partner_labels.csv"
    pd.DataFrame([asdict(r) for r in results]).to_csv(csv_path, index=False)
    plot_path = output_dir / f"{label}__partner_labels.png"
    _plot(results, plot_path)
    return [str(table_path), str(csv_path)], [str(plot_path)]
