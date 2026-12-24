"""Comparison-cell grouping: everything not intentionally varied must match.

A comparison cell fixes dataset/split policy, distribution, agent count,
model, trainer, and every budget; only the algorithm identifier and its own
parameters are the intended variable (design doc, "Comparison cell"). This
is deliberately the *inter-family* cell: `local`/`centralized`/`fedavg`/
`fedprox` carry no topology at all, while `col`/`cowl`/`acol`/`acowl`/
`sim_sacoal_*`/`dis_sacoal_*`/`sim_sacowal_*`/`dis_sacowal_*` do, and the
design doc's own template groups every algorithm into a single
comparison ("Inter-family comparison"). A missing topology therefore
does not, by itself, put an algorithm in a different cell from one that has a
topology. Algorithms that use different topologies are never in the same cell:
each topology gets its own, and the topology-free algorithms are repeated in
every one of them, because their results do not depend on it.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from royalflushlab.analysis.scan import ExperimentRecord
from royalflushlab.config.schemas.experiment import ConcreteExperiment
from royalflushlab.config.schemas.topology import TopologyConfig
from royalflushlab.config.schemas.training import SHARED_INITIAL_WEIGHTS

GROUPS_PREFIX = "groups_"


class ComparisonCellError(ValueError):
    """Raised when two different topologies would share one label."""


def cell_key(record: ExperimentRecord) -> str:
    experiment = record.experiment
    payload = {
        "workload": experiment.workload.to_dict(),
        "data_distribution": experiment.data_distribution.to_dict(),
        "num_agents": experiment.num_agents,
        "training": experiment.training.to_dict(),
        "budgets": experiment.budgets.to_dict(),
    }
    return json.dumps(payload, sort_keys=True)


def topology_label(topology: TopologyConfig) -> str:
    """A filename-safe label with every setting that defines the topology."""
    if topology.source == "custom":
        assert topology.path is not None
        return f"custom_{Path(topology.path).stem}"
    assert topology.name is not None
    parts = [topology.name]
    if topology.name == "small_world":
        parts += [f"k{topology.k}", f"p{topology.p}", f"s{topology.seed}"]
    if topology.seed_policy == "per_run":
        parts.append("per_run")
    return "_".join(parts)


def _topology_label_of(records: list[ExperimentRecord]) -> list[str]:
    """The label of the cell's or study's one topology; empty if none of its algorithms uses one."""
    labels = {topology_label(t) for r in records if (t := r.experiment.topology) is not None}
    return sorted(labels)


def split_by_topology(records: list[ExperimentRecord]) -> dict[str, list[ExperimentRecord]]:
    """Topology label -> the records that use it, plus every topology-free one.

    Records without any topology are one group, under an empty label.

    Raises:
        ComparisonCellError: if two different topologies have the same label.
    """
    topologies: dict[str, TopologyConfig] = {}
    for record in records:
        topology = record.experiment.topology
        if topology is None:
            continue
        label = topology_label(topology)
        if topologies.setdefault(label, topology) != topology:
            raise ComparisonCellError(
                f"Two different topologies are both named '{label}'. Analyze them as separate "
                "projects, or rename one custom topology file."
            )
    if not topologies:
        return {"": list(records)}
    return {
        label: [r for r in records if r.experiment.topology in (None, topology)]
        for label, topology in sorted(topologies.items())
    }


def _initial_weights_label(experiment: ConcreteExperiment) -> list[str]:
    """Names only the exceptions, so default studies keep short filenames."""
    initial_weights = experiment.training.initial_weights
    return [] if initial_weights == SHARED_INITIAL_WEIGHTS else [f"{initial_weights}_init"]


def distribution_label(record: ExperimentRecord) -> str:
    distribution = record.experiment.data_distribution
    if distribution.alpha is not None:
        return f"{distribution.name}_{distribution.alpha}"
    if distribution.num_groups is not None:
        return f"{distribution.name}_{distribution.num_groups}_{distribution.majority_share}"
    return distribution.name


def heterogeneity_sort_key(distribution_label: str) -> tuple[int, float]:
    """Orders distribution labels from least to most heterogeneous: IID
    first, then Dirichlet by descending ``alpha`` (a smaller ``alpha`` is a
    *more* heterogeneous split), e.g. ``iid -> dirichlet_0.5 -> dirichlet_0.3
    -> dirichlet_0.1``. Groups of similar agents come last."""
    if distribution_label == "iid":
        return (0, 0.0)
    if distribution_label.startswith(GROUPS_PREFIX):
        return (2, 0.0)
    _, _, alpha = distribution_label.partition("_")
    return (1, -float(alpha))


def distribution_display_name(distribution_label: str) -> str:
    """Human-readable distribution label for plot/table headers."""
    if distribution_label == "iid":
        return "IID"
    if distribution_label.startswith(GROUPS_PREFIX):
        _, num_groups, share = distribution_label.split("_")
        return f"{num_groups} groups ({float(share):.0%} own classes)"
    _, _, alpha = distribution_label.partition("_")
    return f"Dirichlet (α={alpha})" if alpha else distribution_label  # noqa: RUF001


def _has_groups(experiment: ConcreteExperiment) -> bool:
    return experiment.data_distribution.num_groups is not None


def study_key(record: ExperimentRecord) -> str:
    """Same as :func:`cell_key` but deliberately omitting ``data_distribution``,
    so cells that differ only in distribution (IID vs. one or more Dirichlet
    ``alpha`` values) can still be grouped together for a cross-distribution
    summary view -- without ever averaging their per-distribution results
    together. Every other comparison-cell dimension must still match. Data split
    into groups of similar agents is a separate study, because it is made for
    algorithms that choose partners and is not one more level of label skew."""
    experiment = record.experiment
    payload = {
        "groups": _has_groups(experiment),
        "workload": experiment.workload.to_dict(),
        "num_agents": experiment.num_agents,
        "training": experiment.training.to_dict(),
        "budgets": experiment.budgets.to_dict(),
    }
    return json.dumps(payload, sort_keys=True)


def study_label(records: list[ExperimentRecord]) -> str:
    """A short human-readable label for a study (a group of cells sharing
    everything except distribution), for filenames/titles -- like
    :func:`cell_label` but without the distribution component."""
    if not records:
        return "empty-study"
    experiment = records[0].experiment
    return "__".join(
        [
            experiment.workload.dataset.name,
            experiment.workload.model.name,
            *(["groups"] if _has_groups(experiment) else []),
            f"n{experiment.num_agents:03d}",
            *_topology_label_of(records),
            *_initial_weights_label(experiment),
        ]
    )


def group_by_study(
    records: list[ExperimentRecord],
) -> dict[str, dict[str, list[ExperimentRecord]]]:
    """Groups records into studies, then by cell within each study --
    ``{study_key: {cell_key: records}}``. A study has one topology. Use together
    with :func:`group_by_cell` when a view needs every distribution's cells at
    once (e.g. the per-budget cross-distribution summary), never to merge their
    aggregations."""
    records_by_study: dict[str, list[ExperimentRecord]] = defaultdict(list)
    for record in records:
        records_by_study[study_key(record)].append(record)
    return {
        f"{study}{label}": group_by_cell(topology_records)
        for study, study_records in records_by_study.items()
        for label, topology_records in split_by_topology(study_records).items()
    }


def group_by_cell(records: list[ExperimentRecord]) -> dict[str, list[ExperimentRecord]]:
    groups: dict[str, list[ExperimentRecord]] = defaultdict(list)
    for record in records:
        groups[cell_key(record)].append(record)
    return {
        f"{cell}{label}": topology_records
        for cell, cell_records in groups.items()
        for label, topology_records in split_by_topology(cell_records).items()
    }


def cell_label(records: list[ExperimentRecord]) -> str:
    """A short human-readable label for a comparison cell, for filenames/titles.

    Must stay in sync with every field :func:`cell_key` distinguishes --
    two cells with different keys (e.g. different Dirichlet ``alpha``
    values) must never share a label, or one cell's analysis output
    silently overwrites another's on disk.
    """
    if not records:
        return "empty-cell"
    experiment = records[0].experiment
    return "__".join(
        [
            experiment.workload.dataset.name,
            experiment.workload.model.name,
            distribution_label(records[0]),
            f"n{experiment.num_agents:03d}",
            *_topology_label_of(records),
            *_initial_weights_label(experiment),
        ]
    )
