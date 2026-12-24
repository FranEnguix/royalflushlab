"""How each algorithm changes with the topology and with the number of agents.

Every other table compares algorithms on one network. Here the algorithm is
fixed and the network changes, for one workload and data distribution at a time.
Differences are paired by seed: a seed gives the same test data and starting
weights on every network, although more agents split the training data further.

Each network is compared with a baseline: the sparsest topology for the topology
effect, and the smallest number of agents for the other. All the comparisons in
one table are one family for the Holm correction.
"""

from __future__ import annotations

import itertools
import json
import statistics
from collections import defaultdict
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import typer
from plotly.subplots import make_subplots

from royalflushlab.analysis.aggregate import RunSummary, load_budget_run_summary
from royalflushlab.analysis.comparison_cell import (
    distribution_label,
    topology_label,
)
from royalflushlab.analysis.latex import build_table, escape
from royalflushlab.analysis.metric_names import display_metric_name
from royalflushlab.analysis.paired import (
    LOWER_IS_BETTER,
    MINIMUM_SEEDS,
    PAIRED_METRICS,
    format_p,
    paired_statistics,
    seed_warning,
)
from royalflushlab.analysis.plots import _algorithm_color_map, _write_figure
from royalflushlab.analysis.scan import ExperimentRecord
from royalflushlab.analysis.statistics import holm_adjust, paired_differences, summarize
from royalflushlab.registries.algorithms import (
    ALL_BUDGETS,
    display_name_for_algorithm,
    get_algorithm_info,
)

NO_TOPOLOGY = ""
SPARSE_TO_DENSE = ("ring", "small_world", "custom", "complete")
BYTES_PER_MB = 1_000_000
TOPOLOGY = "topology"
AGENTS = "agents"
EFFECT_TITLES = {TOPOLOGY: "topology", AGENTS: "number of agents"}


@dataclass(frozen=True)
class Network:
    num_agents: int
    topology: str
    """Topology name, or ``NO_TOPOLOGY`` for an algorithm that does not use one."""


Runs = dict[str, dict[Network, dict[int, RunSummary]]]
"""Algorithm -> network -> seed -> summary at one budget."""


@dataclass(frozen=True)
class NetworkContrast:
    algorithm: str
    fixed: str
    """The part of the network that both sides share."""
    baseline: str
    other: str
    n_seeds: int
    mean_difference: float
    """Other minus baseline, in the metric's own unit."""
    ci_low: float
    ci_high: float
    rank_biserial: float
    wins: int
    """Seeds where the other network is better than the baseline."""
    ties: int
    losses: int
    p_value: float
    p_holm: float
    baseline_megabytes: float
    other_megabytes: float


def _density_rank(topology: str) -> tuple[int, str]:
    for rank, prefix in enumerate(SPARSE_TO_DENSE):
        if topology.startswith(prefix):
            return rank, topology
    return len(SPARSE_TO_DENSE), topology


def _display_topology(topology: str) -> str:
    return topology.replace("_", " ").capitalize() if topology else "No topology"


def _topology_names(records: list[ExperimentRecord]) -> dict[str, str]:
    """Full topology label -> the name used across agent counts.

    The number of neighbors usually grows with the number of agents, so the
    topology is named by its kind alone, unless one agent count uses two
    topologies of the same kind.
    """
    kinds: dict[str, str] = {}
    by_network: dict[tuple[int, str], set[str]] = defaultdict(set)
    for record in records:
        topology = record.experiment.topology
        if topology is not None:
            label = topology_label(topology)
            kinds[label] = topology.name or label
            by_network[record.experiment.num_agents, kinds[label]].add(label)
    if any(len(labels) > 1 for labels in by_network.values()):
        return {label: label for label in kinds}
    return kinds


def _load_runs(records: list[ExperimentRecord], *, budget_name: str) -> Runs:
    names = _topology_names(records)
    runs: Runs = defaultdict(dict)
    for record in records:
        experiment = record.experiment
        algorithm = experiment.algorithm.name
        if budget_name not in get_algorithm_info(algorithm).applicable_budgets:
            continue
        topology = experiment.topology
        network = Network(
            num_agents=experiment.num_agents,
            topology=NO_TOPOLOGY if topology is None else names[topology_label(topology)],
        )
        summaries = {
            run.seed: summary
            for run in record.runs
            if (
                summary := load_budget_run_summary(
                    run.run_dir, seed=run.seed, algorithm_name=algorithm, budget_name=budget_name
                )
            )
            is not None
        }
        if summaries:
            runs[algorithm][network] = summaries
    return dict(runs)


def _network_pairs(networks: list[Network], effect: str) -> list[tuple[Network, Network]]:
    """(baseline, other) for each network that differs from a baseline only in ``effect``."""
    fixed: Callable[[Network], object]
    order: Callable[[Network], object]
    if effect == TOPOLOGY:
        fixed, order = lambda n: n.num_agents, lambda n: _density_rank(n.topology)
    else:
        fixed, order = lambda n: _density_rank(n.topology), lambda n: n.num_agents
    ordered = sorted(networks, key=lambda n: (fixed(n), order(n)))
    pairs: list[tuple[Network, Network]] = []
    for _, group in itertools.groupby(ordered, key=fixed):
        baseline, *others = group
        pairs.extend((baseline, other) for other in others)
    return pairs


def _names(network: Network, effect: str) -> tuple[str, str]:
    """(the part that changes, the part that is fixed)."""
    agents, topology = f"{network.num_agents} agents", _display_topology(network.topology)
    return (topology, agents) if effect == TOPOLOGY else (agents, topology)


def _megabytes(summaries: dict[int, RunSummary]) -> float:
    return statistics.mean(s.model_bytes + s.control_bytes for s in summaries.values()) / (
        BYTES_PER_MB
    )


def _values(summaries: dict[int, RunSummary], metric_name: str) -> dict[int, float]:
    return {
        seed: summary.test_metrics[metric_name]
        for seed, summary in summaries.items()
        if metric_name in summary.test_metrics
    }


def network_contrasts(
    runs: Runs, *, effect: str, metric_name: str, analysis_seed: int
) -> list[NetworkContrast]:
    raw: list[NetworkContrast] = []
    for algorithm, by_network in sorted(runs.items()):
        if algorithm == "centralized":
            continue  # it pools the data of every agent, so no network changes it
        for baseline, other in _network_pairs(list(by_network), effect):
            by_seed = paired_differences(
                _values(by_network[other], metric_name), _values(by_network[baseline], metric_name)
            )
            if len(by_seed) < MINIMUM_SEEDS:
                continue
            measured = paired_statistics(
                [by_seed[seed] for seed in sorted(by_seed)],
                lower_is_better=metric_name in LOWER_IS_BETTER,
                analysis_seed=analysis_seed,
            )
            baseline_name, fixed = _names(baseline, effect)
            raw.append(
                NetworkContrast(
                    algorithm=algorithm,
                    fixed=fixed,
                    baseline=baseline_name,
                    other=_names(other, effect)[0],
                    **measured,  # type: ignore[arg-type]
                    p_holm=1.0,
                    baseline_megabytes=_megabytes(by_network[baseline]),
                    other_megabytes=_megabytes(by_network[other]),
                )
            )
    adjusted = holm_adjust([c.p_value for c in raw])
    return [replace(c, p_holm=p) for c, p in zip(raw, adjusted, strict=True)]


def network_table(
    contrasts: list[NetworkContrast],
    *,
    label: str,
    effect: str,
    metric_name: str,
    budget_name: str,
) -> str:
    direction = "lower" if metric_name in LOWER_IS_BETTER else "higher"
    return build_table(
        caption=(
            f"Effect of the {EFFECT_TITLES[effect]} on each algorithm "
            f"({display_metric_name(metric_name)}, {direction} is better, global test, score when "
            f"the {budget_name} budget was reached), {label}. Other minus baseline, paired by "
            "seed, with an unadjusted 95% bootstrap CI. Exact two-sided Wilcoxon signed-rank "
            f"test, Holm-adjusted over the {len(contrasts)} comparisons in this table."
            f"{seed_warning([c.n_seeds for c in contrasts])}"
        ),
        label=f"tab:network-{effect}-{budget_name}-{metric_name}-{label}",
        column_names=[
            "Algorithm",
            "Network",
            "Baseline",
            "Other",
            "Mean difference",
            "Wins/ties/losses",
            "p",
            "p (Holm)",
            "Seeds",
            "MB sent (baseline, other)",
        ],
        rows=[
            [
                escape(display_name_for_algorithm(c.algorithm)),
                escape(c.fixed),
                escape(c.baseline),
                escape(c.other),
                f"{c.mean_difference:+.4f} [{c.ci_low:+.4f}, {c.ci_high:+.4f}]",
                f"{c.wins}/{c.ties}/{c.losses}",
                format_p(c.p_value).replace("<", "$<$"),
                format_p(c.p_holm).replace("<", "$<$"),
                str(c.n_seeds),
                f"{c.baseline_megabytes:.1f}, {c.other_megabytes:.1f}",
            ]
            for c in contrasts
        ],
    )


def plot_network_effect(
    runs: Runs, *, effect: str, metric_name: str, analysis_seed: int, output_path: Path
) -> None:
    """One panel per value of the fixed part of the network, one line per
    algorithm across the part that changes: mean and 95% bootstrap CI.
    Algorithms that use no topology are dashed, and repeated in every panel or
    position, because their result does not depend on it."""
    networks = {n for by_network in runs.values() for n in by_network}
    agent_counts = sorted({n.num_agents for n in networks})
    topologies = sorted({n.topology for n in networks if n.topology}, key=_density_rank)
    topologies = topologies or [NO_TOPOLOGY]
    by_topology = effect == TOPOLOGY
    panels = [str(n) for n in agent_counts] if by_topology else topologies
    titles = (
        [f"{n} agents" for n in agent_counts]
        if by_topology
        else [_display_topology(t) for t in topologies]
    )
    figure = make_subplots(rows=1, cols=len(panels), subplot_titles=titles, shared_yaxes=True)
    colors = _algorithm_color_map(list(runs))
    shown: set[str] = set()
    for column in range(1, len(panels) + 1):
        positions = (
            [Network(agent_counts[column - 1], t) for t in topologies]
            if by_topology
            else [Network(n, topologies[column - 1]) for n in agent_counts]
        )
        for algorithm in sorted(runs):
            free = not get_algorithm_info(algorithm).requires_topology
            xs, means, above, below = [], [], [], []
            for position in positions:
                key = Network(position.num_agents, NO_TOPOLOGY) if free else position
                values = list(_values(runs[algorithm].get(key, {}), metric_name).values())
                if not values:
                    continue
                summary = summarize(values, analysis_seed=analysis_seed)
                assert summary.ci_low is not None and summary.ci_high is not None
                xs.append(
                    _display_topology(position.topology) if by_topology else str(key.num_agents)
                )
                means.append(summary.mean)
                above.append(summary.ci_high - summary.mean)
                below.append(summary.mean - summary.ci_low)
            if not xs:
                continue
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
                    line={"color": colors[algorithm], "dash": "dash" if free else "solid"},
                    name=display_name_for_algorithm(algorithm),
                    legendgroup=algorithm,
                    showlegend=algorithm not in shown,
                ),
                row=1,
                col=column,
            )
            shown.add(algorithm)
    metric = display_metric_name(metric_name)
    figure.update_layout(
        title=f"{metric} by {EFFECT_TITLES[effect]}, mean and 95% CI",
        template="plotly_white",
        width=max(700, 200 + 350 * len(panels)),
    )
    figure.update_xaxes(type="category", title_text="Topology" if by_topology else "Agents")
    figure.update_yaxes(title_text=metric, col=1)
    _write_figure(figure, output_path)


def _group_by_everything_else(
    records: list[ExperimentRecord],
) -> dict[str, list[ExperimentRecord]]:
    """Label -> records that differ only in algorithm, topology, and number of agents."""
    groups: dict[str, list[ExperimentRecord]] = defaultdict(list)
    for record in records:
        experiment = record.experiment
        key = [
            experiment.workload.to_dict(),
            experiment.data_distribution.to_dict(),
            experiment.training.to_dict(),
            experiment.budgets.to_dict(),
        ]
        groups[json.dumps(key, sort_keys=True)].append(record)
    by_label: dict[str, list[list[ExperimentRecord]]] = defaultdict(list)
    for members in groups.values():
        workload = members[0].experiment.workload
        label = "__".join(
            [workload.dataset.name, workload.model.name, distribution_label(members[0])]
        )
        by_label[label].append(members)
    for label, candidates in by_label.items():
        if len(candidates) > 1:
            typer.echo(
                f"Warning: '{label}' was run with several training settings or budgets, so its "
                "networks are not compared. Use one project for each.",
                err=True,
            )
    return {label: groups[0] for label, groups in by_label.items() if len(groups) == 1}


def write_network_effects(
    records: list[ExperimentRecord], *, analysis_seed: int, by_budget_dir: Path
) -> tuple[list[str], list[str]]:
    """Write a plot and a table per effect, metric, and budget, plus one CSV with
    every number, for each workload and distribution run on several networks.
    Returns the table paths (CSV included) and the plot paths."""
    tables: list[str] = []
    plots: list[str] = []
    # Nothing to compare; also spares projects whose training settings vary on purpose.
    agent_counts = {r.experiment.num_agents for r in records}
    topologies = {r.experiment.topology for r in records if r.experiment.topology is not None}
    if len(agent_counts) < 2 and len(topologies) < 2:
        return tables, plots
    for (label, members), budget_name in itertools.product(
        _group_by_everything_else(records).items(), ALL_BUDGETS
    ):
        runs = _load_runs(members, budget_name=budget_name)
        output_dir = by_budget_dir / budget_name / "network"
        rows: list[dict[str, object]] = []
        for effect, metric_name in itertools.product(EFFECT_TITLES, PAIRED_METRICS):
            contrasts = network_contrasts(
                runs, effect=effect, metric_name=metric_name, analysis_seed=analysis_seed
            )
            if not contrasts:
                continue
            output_dir.mkdir(parents=True, exist_ok=True)
            stem = f"{label}__{metric_name}_by_{effect}"
            table_path = output_dir / f"{stem}.tex"
            table_path.write_text(
                network_table(
                    contrasts,
                    label=label,
                    effect=effect,
                    metric_name=metric_name,
                    budget_name=budget_name,
                ),
                encoding="utf-8",
            )
            tables.append(str(table_path))
            plot_path = output_dir / f"{stem}.png"
            plot_network_effect(
                runs,
                effect=effect,
                metric_name=metric_name,
                analysis_seed=analysis_seed,
                output_path=plot_path,
            )
            plots.append(str(plot_path))
            rows.extend(
                {"effect": effect, "metric_name": metric_name, **asdict(c)} for c in contrasts
            )
        if rows:
            csv_path = output_dir / f"{label}__network_effects.csv"
            pd.DataFrame(rows).to_csv(csv_path, index=False)
            tables.append(str(csv_path))
    return tables, plots
