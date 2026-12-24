"""Choices made from validation results before the final comparison.

Two kinds, both made separately for each workload (dataset and model):

- ``variant``: one partner rule (Sim or Dis, kappa or tau, and its parameters)
  for SACoaL and SACowaL together. Both families then differ only in how models
  are combined, so they can be compared with each other.
- ``tuning``: the best learning rate and own parameters of every algorithm.

Both are made on projects whose seeds are not reused in the final comparison,
and never read a test metric. A candidate is an algorithm together with its
parameters and learning rate, or a partner rule run in both families. Its score
is macro F1 on validation data when the budget was reached, averaged over seeds
and then over comparison cells, so that every data distribution, topology, and
number of agents counts the same. The highest mean wins; ties go to the lower
mean rank, then to the algorithm identifier.
"""

from __future__ import annotations

import json
import statistics
from collections import defaultdict
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from scipy.stats import rankdata

from royalflushlab.analysis.aggregate import RunSummary, load_budget_run_summary
from royalflushlab.analysis.comparison_cell import group_by_cell
from royalflushlab.analysis.scan import ExperimentRecord
from royalflushlab.evaluation.metrics import POOLED_VALIDATION_SPLIT
from royalflushlab.registries.algorithms import ALGORITHM_FAMILIES

SCHEMA_VERSION = 3
SELECTION_METRIC = "f1_macro"
VARIANT = "variant"
TUNING = "tuning"
PARTNER_RULE = "partner_rule"
COALITION_FAMILIES: tuple[str, ...] = ("sacoal", "sacowal")
COALITION_VARIANTS: tuple[str, ...] = tuple(
    name for family in COALITION_FAMILIES for name in ALGORITHM_FAMILIES[family]
)
RANDOM_CONTROLS: dict[str, str] = {f"random_{family}": family for family in COALITION_FAMILIES}
"""Control with random partners -> its family."""
SELECTION_RULE = (
    "highest mean validation score when the budget was reached, cells weighted equally (and, for "
    "a partner rule, both families); "
    "ties by lower mean rank, then algorithm identifier"
)

COMMUNICATION_PARAMS = frozenset({"consensus_iterations", "consensus_step_warmup_iterations"})
"""Set by the network so that every algorithm communicates the same. They differ
between topologies and agent counts, and are never what is being chosen."""

Block = tuple[str, int]
"""Comparison cell key (with the family, for a partner rule) and run seed."""


class SelectionError(ValueError):
    """Raised when a choice cannot be made, or cannot be applied, fairly."""


@dataclass(frozen=True)
class RankedCandidate:
    algorithm: dict[str, Any]
    """For a partner rule, ``name`` is the rule, such as ``sim_kappa``."""
    mean_value: float
    mean_rank: float
    n_blocks: int
    mean_by_family: dict[str, float] = field(default_factory=dict)
    """Partner rules only: the mean of each family, to show what sharing a rule costs it."""


@dataclass(frozen=True)
class Selection:
    kind: str
    project: str
    budget_name: str
    seeds: tuple[int, ...]
    rankings: dict[str, dict[str, tuple[RankedCandidate, ...]]]
    """Workload label -> group -> candidates, best first. A variant selection has
    the single group ``partner_rule``; a tuning has one group per algorithm."""

    def chosen(self, workload: str) -> dict[str, dict[str, Any]]:
        """Chosen algorithm for one workload, by algorithm name for a tuning and by
        family (``sacoal``, ``sacowal``) for a variant selection.

        Raises:
            SelectionError: if the workload was not part of the project.
        """
        if workload not in self.rankings:
            raise SelectionError(
                f"Project '{self.project}' made no choice for '{workload}'; it covers "
                f"{sorted(self.rankings)}."
            )
        if self.kind == VARIANT:
            rule = self.rankings[workload][PARTNER_RULE][0].algorithm
            return {
                family: {**rule, "name": variant_name(rule["name"], family)}
                for family in COALITION_FAMILIES
            }
        return {group: ranking[0].algorithm for group, ranking in self.rankings[workload].items()}


def variant_name(rule: str, family: str) -> str:
    """``("sim_kappa", "sacoal")`` -> ``sim_sacoal_kappa``."""
    orientation, _, selection = rule.partition("_")
    return f"{orientation}_{family}_{selection}"


def split_variant_name(name: str) -> tuple[str, str]:
    """``sim_sacoal_kappa`` -> ``("sim_kappa", "sacoal")``."""
    orientation, family, selection = name.split("_")
    return f"{orientation}_{selection}", family


def workload_label(record: ExperimentRecord) -> str:
    workload = record.experiment.workload
    return f"{workload.dataset.name}__{workload.model.name}"


def group_by_workload(records: list[ExperimentRecord]) -> dict[str, list[ExperimentRecord]]:
    groups: dict[str, list[ExperimentRecord]] = defaultdict(list)
    for record in records:
        groups[workload_label(record)].append(record)
    for label, members in groups.items():
        if len({json.dumps(r.experiment.workload.to_dict(), sort_keys=True) for r in members}) > 1:
            raise SelectionError(
                f"'{label}' was run with several dropout or split settings; use one project each."
            )
    return dict(sorted(groups.items()))


def _candidate_key(algorithm: dict[str, Any]) -> str:
    return json.dumps(algorithm, sort_keys=True)


def without_communication_params(algorithm: dict[str, Any]) -> dict[str, Any]:
    if "params" not in algorithm:
        return algorithm
    params = {k: v for k, v in algorithm["params"].items() if k not in COMMUNICATION_PARAMS}
    rest = {key: value for key, value in algorithm.items() if key != "params"}
    return {**rest, "params": params} if params else rest


def _candidate_keys(records: list[ExperimentRecord]) -> dict[str, str]:
    """Experiment identifier -> candidate. Communication parameters are part of a
    candidate only when it used the same ones on every network."""
    variants: dict[str, set[str]] = defaultdict(set)
    for record in records:
        algorithm = record.experiment.algorithm.to_dict()
        key = _candidate_key(without_communication_params(algorithm))
        variants[key].add(_candidate_key(algorithm))
    result = {}
    for record in records:
        algorithm = record.experiment.algorithm.to_dict()
        key = _candidate_key(without_communication_params(algorithm))
        full = variants[key]
        result[record.experiment_id] = next(iter(full)) if len(full) == 1 else key
    return result


def _mean_over_cells(values: dict[Block, float]) -> float:
    by_cell: dict[str, list[float]] = defaultdict(list)
    for (cell, _seed), value in values.items():
        by_cell[cell].append(value)
    return statistics.mean(statistics.mean(cell_values) for cell_values in by_cell.values())


def rank_candidates(scores: dict[str, dict[Block, float]]) -> list[RankedCandidate]:
    """Rank candidates (JSON key -> block -> score, higher is better), best first.

    Raises:
        SelectionError: if the candidates were not all run on the same blocks.
    """
    blocks = set().union(*scores.values())
    for key, values in scores.items():
        if set(values) != blocks:
            raise SelectionError(
                f"Candidate {key} covers {len(values)} of {len(blocks)} (cell, seed) blocks. "
                "Every candidate needs the same cells and seeds."
            )
    keys = sorted(scores)
    ranks: dict[str, dict[Block, float]] = {key: {} for key in keys}
    for block in blocks:
        block_ranks = rankdata([-scores[key][block] for key in keys])
        for key, rank in zip(keys, block_ranks, strict=True):
            ranks[key][block] = float(rank)
    ranked = [
        RankedCandidate(
            algorithm=json.loads(key),
            mean_value=_mean_over_cells(scores[key]),
            mean_rank=_mean_over_cells(ranks[key]),
            n_blocks=len(blocks),
        )
        for key in keys
    ]
    return sorted(
        ranked,
        # Rounded so that floating-point noise cannot break a tie.
        key=lambda c: (
            -round(c.mean_value, 9),
            round(c.mean_rank, 9),
            _candidate_key(c.algorithm),
        ),
    )


def _validation_score(summary: RunSummary, run_dir: Path) -> float:
    """Agent-owned models are scored on every agent's validation data together,
    which is also the server's validation set."""
    pooled = summary.aggregation == "agent_mean"
    metrics = summary.pooled_validation_metrics if pooled else summary.validation_metrics
    if SELECTION_METRIC not in metrics:
        raise SelectionError(
            f"'{run_dir}' has no '{POOLED_VALIDATION_SPLIT if pooled else 'validation'}' metrics. "
            "It was recorded by an older version and must be run again."
        )
    return metrics[SELECTION_METRIC]


def _scores(records: list[ExperimentRecord], *, budget_name: str) -> dict[str, dict[Block, float]]:
    scores: dict[str, dict[Block, float]] = defaultdict(dict)
    candidates = _candidate_keys(records)
    for cell, cell_records in group_by_cell(records).items():
        for record in cell_records:
            algorithm = record.experiment.algorithm
            key = candidates[record.experiment_id]
            for run in record.runs:
                summary = load_budget_run_summary(
                    run.run_dir,
                    seed=run.seed,
                    algorithm_name=algorithm.name,
                    budget_name=budget_name,
                )
                if summary is None:
                    raise SelectionError(f"'{run.run_dir}' never reached '{budget_name}'.")
                if (cell, run.seed) in scores[key]:
                    raise SelectionError(
                        f"Candidate {key} was run twice for seed {run.seed} on the same network. "
                        f"{sorted(COMMUNICATION_PARAMS)} are not tuned: use one value per network."
                    )
                scores[key][cell, run.seed] = _validation_score(summary, run.run_dir)
    return dict(scores)


def _seeds(records: list[ExperimentRecord]) -> tuple[int, ...]:
    return tuple(sorted({run.seed for record in records for run in record.runs}))


def _rank_partner_rules(
    records: list[ExperimentRecord], *, budget_name: str
) -> tuple[RankedCandidate, ...]:
    scores: dict[str, dict[Block, float]] = defaultdict(dict)
    by_family: dict[str, dict[str, dict[Block, float]]] = defaultdict(lambda: defaultdict(dict))
    for key, values in _scores(records, budget_name=budget_name).items():
        algorithm = without_communication_params(json.loads(key))
        rule, family = split_variant_name(algorithm["name"])
        rule_key = _candidate_key({**algorithm, "name": rule})
        for (cell, seed), value in values.items():
            scores[rule_key][f"{family}|{cell}", seed] = value
            by_family[rule_key][family][cell, seed] = value
    return tuple(
        replace(
            candidate,
            mean_by_family={
                family: _mean_over_cells(values)
                for family, values in sorted(by_family[_candidate_key(candidate.algorithm)].items())
            },
        )
        for candidate in rank_candidates(dict(scores))
    )


def select_variant(records: list[ExperimentRecord], *, project: str, budget_name: str) -> Selection:
    """Choose one partner rule for SACoaL and SACowaL together, for each workload.

    Raises:
        SelectionError: if a workload was not run with both families.
    """
    members = [r for r in records if r.experiment.algorithm.name in COALITION_VARIANTS]
    if not members:
        raise SelectionError(f"Project '{project}' has no SACoaL or SACowaL experiments.")
    for workload, group in group_by_workload(members).items():
        families = {split_variant_name(r.experiment.algorithm.name)[1] for r in group}
        if missing := sorted(set(COALITION_FAMILIES) - families):
            raise SelectionError(
                f"'{workload}' has no {missing[0]} experiments. One partner rule is chosen for "
                "SACoaL and SACowaL together, so run the same variants of both."
            )
    return Selection(
        kind=VARIANT,
        project=project,
        budget_name=budget_name,
        seeds=_seeds(members),
        rankings={
            workload: {PARTNER_RULE: _rank_partner_rules(group, budget_name=budget_name)}
            for workload, group in group_by_workload(members).items()
        },
    )


def learning_rates(records: list[ExperimentRecord]) -> dict[str, tuple[float, ...]]:
    """Algorithm name -> the learning rates it was run with, in ascending order."""
    rates: dict[str, set[float]] = defaultdict(set)
    for record in records:
        rates[record.experiment.algorithm.name].add(record.experiment.algorithm_training.lr)
    return {name: tuple(sorted(values)) for name, values in rates.items()}


def _check_equal_tuning(workload: str, records: list[ExperimentRecord]) -> None:
    if len({json.dumps(r.experiment.training.to_dict(), sort_keys=True) for r in records}) > 1:
        raise SelectionError(
            f"'{workload}' has several 'training' settings. List the learning rates next to each "
            "algorithm's name ('lr'), not under 'training'."
        )
    rates = learning_rates(records)
    if len(set(rates.values())) > 1:
        listed = "; ".join(f"{name}: {list(values)}" for name, values in sorted(rates.items()))
        raise SelectionError(
            f"'{workload}' did not try the same learning rates for every algorithm ({listed})."
        )


def tune_algorithms(
    records: list[ExperimentRecord], *, project: str, budget_name: str
) -> Selection:
    """Choose the learning rate and own parameters of every algorithm, for each workload.

    Raises:
        SelectionError: if the algorithms did not all try the same learning rates.
    """
    if not records:
        raise SelectionError(f"Project '{project}' has no successful experiments.")
    rankings: dict[str, dict[str, tuple[RankedCandidate, ...]]] = {}
    for workload, group in group_by_workload(records).items():
        _check_equal_tuning(workload, group)
        by_algorithm: dict[str, dict[str, dict[Block, float]]] = defaultdict(dict)
        for key, values in _scores(group, budget_name=budget_name).items():
            by_algorithm[json.loads(key)["name"]][key] = values
        rankings[workload] = {
            name: tuple(rank_candidates(by_algorithm[name])) for name in sorted(by_algorithm)
        }
    return Selection(
        kind=TUNING,
        project=project,
        budget_name=budget_name,
        seeds=_seeds(records),
        rankings=rankings,
    )


def write_selection(path: Path, selection: Selection) -> None:
    payload = {
        "schema_version": SCHEMA_VERSION,
        "kind": selection.kind,
        "project": selection.project,
        "budget": selection.budget_name,
        "metric": SELECTION_METRIC,
        "rule": SELECTION_RULE,
        "seeds": list(selection.seeds),
        "chosen": {workload: selection.chosen(workload) for workload in selection.rankings},
        "rankings": {
            workload: {
                group: [
                    {
                        "algorithm": c.algorithm,
                        "mean_value": c.mean_value,
                        "mean_rank": c.mean_rank,
                        "n_blocks": c.n_blocks,
                        "mean_by_family": c.mean_by_family,
                    }
                    for c in ranking
                ]
                for group, ranking in groups.items()
            }
            for workload, groups in selection.rankings.items()
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def read_selection(path: Path, *, kind: str) -> Selection:
    """Load a file written by :func:`write_selection`.

    Raises:
        SelectionError: if the file is missing, invalid, or of another kind.
    """
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload["schema_version"] != SCHEMA_VERSION:
            raise SelectionError(
                f"'{path}' was written by an older version; repeat the choice with this one."
            )
        if payload["kind"] != kind:
            raise SelectionError(f"'{path}' is a {payload['kind']} file, not a {kind} one.")
        return Selection(
            kind=payload["kind"],
            project=payload["project"],
            budget_name=payload["budget"],
            seeds=tuple(payload["seeds"]),
            rankings={
                workload: {
                    group: tuple(RankedCandidate(**candidate) for candidate in ranking)
                    for group, ranking in groups.items()
                }
                for workload, groups in payload["rankings"].items()
            },
        )
    except (OSError, json.JSONDecodeError, KeyError, TypeError) as exc:
        raise SelectionError(f"'{path}' is not a readable selection file: {exc}") from exc


def comparison_members(
    selection: Selection | None, workload: str, present: list[str]
) -> tuple[str, ...]:
    """``present`` without the coalition variants that were not chosen for ``workload``."""
    if selection is None:
        return tuple(present)
    chosen = {algorithm["name"] for algorithm in selection.chosen(workload).values()}
    return tuple(name for name in present if name in chosen or name not in COALITION_VARIANTS)


def _check_chosen_variants(
    workload: str, chosen: dict[str, dict[str, Any]], run: list[dict[str, Any]]
) -> None:
    for family, variant in chosen.items():
        name = variant["name"]
        found = [a for a in run if a["name"] == name]
        if not found:
            raise SelectionError(f"'{workload}': '{name}' was chosen but not run.")
        # The learning rate is chosen later, by the tuning.
        if any(_without_lr(a) != _without_lr(variant) for a in found):
            raise SelectionError(
                f"'{workload}': '{name}' was run with parameters other than the chosen ones: "
                f"{variant.get('params', {})}."
            )
        epochs = variant["params"]["bootstrap_epochs"]
        for control in run:
            if (
                RANDOM_CONTROLS.get(control["name"]) == family
                and control["params"]["bootstrap_epochs"] != epochs
            ):
                raise SelectionError(
                    f"'{workload}': '{control['name']}' needs the same initial training as "
                    f"'{name}' (bootstrap_epochs: {epochs})."
                )


def _without_lr(algorithm: dict[str, Any]) -> dict[str, Any]:
    own = without_communication_params(algorithm)
    return {key: value for key, value in own.items() if key != "lr"}


def check_final_comparison(
    records: list[ExperimentRecord], *, selection: Selection | None, tuning: Selection | None
) -> None:
    """Raise unless ``records`` are a fair final comparison: new seeds only, the
    chosen partner rule in both families, and every algorithm as tuned."""
    seeds = set(_seeds(records))
    for choice in (selection, tuning):
        if choice is not None and (reused := sorted(seeds & set(choice.seeds))):
            raise SelectionError(
                f"Seeds {reused} were already used in the project '{choice.project}'. "
                "Run the final comparison with new seeds."
            )
    for workload, members in group_by_workload(records).items():
        run = [r.experiment.algorithm.to_dict() for r in members]
        if selection is not None:
            _check_chosen_variants(workload, selection.chosen(workload), run)
        if tuning is not None:
            tuned = tuning.chosen(workload)
            compared = comparison_members(selection, workload, sorted({a["name"] for a in run}))
            for algorithm in run:
                name = algorithm["name"]
                if name not in compared:
                    continue
                if name not in tuned:
                    raise SelectionError(f"'{workload}': '{name}' was never tuned.")
                if without_communication_params(algorithm) != without_communication_params(
                    tuned[name]
                ):
                    raise SelectionError(
                        f"'{workload}': '{name}' was not run as tuned. Expected {tuned[name]}, "
                        f"found {algorithm}."
                    )
