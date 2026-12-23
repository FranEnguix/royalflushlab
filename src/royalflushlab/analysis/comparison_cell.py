"""Comparison-cell grouping: everything not intentionally varied must match.

A comparison cell fixes dataset/split policy, distribution, agent count,
model, trainer, and every budget; only the algorithm identifier and its own
parameters are the intended variable (design doc, "Comparison cell"). This
is deliberately the *inter-family* cell: `local`/`centralized`/`fedavg`/
`fedprox` carry no topology at all, while `col`/`cowl`/`acol`/`acowl`/
`sim_sacoal_*`/`dis_sacoal_*`/`sim_sacowal_*`/`dis_sacowal_*` do, and the
design doc's own template groups all sixteen algorithms into a single
comparison ("Inter-family comparison"). A missing topology therefore does
not, by itself, put an algorithm in a different cell from one that has a
topology. What *is* required
("all algorithms that use a topology must use the same resolved topology
for a given run seed") is validated separately by
:func:`validate_topology_consistency`, which raises rather than silently
merging genuinely incompatible topology-based results.
"""

from __future__ import annotations

import json
from collections import defaultdict

from royalflushlab.analysis.scan import ExperimentRecord
from royalflushlab.config.schemas.experiment import ConcreteExperiment
from royalflushlab.config.schemas.training import SHARED_INITIAL_WEIGHTS


class ComparisonCellError(ValueError):
    """Raised when a nominal comparison cell contains genuinely incompatible
    topology-based experiments (different topology definitions)."""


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


def _initial_weights_label(experiment: ConcreteExperiment) -> list[str]:
    """Names only the exceptions, so default studies keep short filenames."""
    initial_weights = experiment.training.initial_weights
    return [] if initial_weights == SHARED_INITIAL_WEIGHTS else [f"{initial_weights}_init"]


def _distribution_label(record: ExperimentRecord) -> str:
    distribution = record.experiment.data_distribution
    if distribution.alpha is not None:
        return f"{distribution.name}_{distribution.alpha}"
    return distribution.name


def heterogeneity_sort_key(distribution_label: str) -> tuple[int, float]:
    """Orders distribution labels from least to most heterogeneous: IID
    first, then Dirichlet by descending ``alpha`` (a smaller ``alpha`` is a
    *more* heterogeneous split), e.g. ``iid -> dirichlet_0.5 -> dirichlet_0.3
    -> dirichlet_0.1``."""
    if distribution_label == "iid":
        return (0, 0.0)
    _, _, alpha = distribution_label.partition("_")
    return (1, -float(alpha))


def distribution_display_name(distribution_label: str) -> str:
    """Human-readable distribution label for plot/table headers."""
    if distribution_label == "iid":
        return "IID"
    _, _, alpha = distribution_label.partition("_")
    return f"Dirichlet (α={alpha})" if alpha else distribution_label  # noqa: RUF001


def study_key(record: ExperimentRecord) -> str:
    """Same as :func:`cell_key` but deliberately omitting ``data_distribution``,
    so cells that differ only in distribution (IID vs. one or more Dirichlet
    ``alpha`` values) can still be grouped together for a cross-distribution
    summary view -- without ever averaging their per-distribution results
    together. Every other comparison-cell dimension must still match."""
    experiment = record.experiment
    payload = {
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
            f"n{experiment.num_agents:03d}",
            *_initial_weights_label(experiment),
        ]
    )


def group_by_study(
    records: list[ExperimentRecord],
) -> dict[str, dict[str, list[ExperimentRecord]]]:
    """Groups records into studies, then by cell within each study --
    ``{study_key: {cell_key: records}}``. Use together with :func:`group_by_cell`
    when a view needs every distribution's cells at once (e.g. the
    per-budget cross-distribution summary), never to merge their
    aggregations."""
    records_by_study: dict[str, list[ExperimentRecord]] = defaultdict(list)
    for record in records:
        records_by_study[study_key(record)].append(record)
    return {
        study: group_by_cell(study_records) for study, study_records in records_by_study.items()
    }


def validate_topology_consistency(records: list[ExperimentRecord]) -> None:
    """Raise if topology-using records in the same cell disagree on topology."""
    topologies = {
        json.dumps(record.experiment.topology.to_dict(), sort_keys=True)
        for record in records
        if record.experiment.topology is not None
    }
    if len(topologies) > 1:
        raise ComparisonCellError(
            "Comparison cell contains topology-based experiments with different "
            f"topology definitions: {sorted(topologies)}. These are not a valid "
            "comparison cell and must be split into separate projects/analyses."
        )


def group_by_cell(records: list[ExperimentRecord]) -> dict[str, list[ExperimentRecord]]:
    groups: dict[str, list[ExperimentRecord]] = defaultdict(list)
    for record in records:
        groups[cell_key(record)].append(record)
    for cell_records in groups.values():
        validate_topology_consistency(cell_records)
    return dict(groups)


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
            _distribution_label(records[0]),
            f"n{experiment.num_agents:03d}",
            *_initial_weights_label(experiment),
        ]
    )
