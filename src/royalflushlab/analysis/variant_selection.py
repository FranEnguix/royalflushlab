"""Chooses one variant per semantic coalition family from validation results.

The choice is made on a selection project whose seeds are not reused in the
final comparison, and never reads a test metric. A candidate is an algorithm
together with its parameters, so a parameter sweep is covered too.

Candidates are ranked within each block (one comparison cell and run seed) by
macro F1 on the pooled validation data. The lowest mean rank wins, with every
cell weighted equally; ties go to the higher mean F1, then to the algorithm
identifier.
"""

from __future__ import annotations

import json
import statistics
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from scipy.stats import rankdata

from royalflushlab.analysis.aggregate import load_budget_run_summary
from royalflushlab.analysis.comparison_cell import group_by_cell
from royalflushlab.analysis.scan import ExperimentRecord
from royalflushlab.evaluation.metrics import POOLED_VALIDATION_SPLIT
from royalflushlab.registries.algorithms import ALGORITHM_FAMILIES

SCHEMA_VERSION = 1
SELECTION_METRIC = "f1_macro"
SELECTABLE_FAMILIES: tuple[str, ...] = ("sacoal", "sacowal")
SELECTION_RULE = (
    "lowest mean rank within (comparison cell, seed) blocks, cells weighted equally; "
    "ties by higher mean value, then algorithm identifier"
)

Block = tuple[str, int]
"""Comparison cell key and run seed."""


class SelectionError(ValueError):
    """Raised when a selection cannot be made, or cannot be applied, fairly."""


@dataclass(frozen=True)
class RankedCandidate:
    algorithm: dict[str, Any]
    mean_rank: float
    mean_value: float
    n_blocks: int


@dataclass(frozen=True)
class Selection:
    project: str
    budget_name: str
    seeds: tuple[int, ...]
    ranking_by_family: dict[str, tuple[RankedCandidate, ...]]

    @property
    def selected(self) -> dict[str, dict[str, Any]]:
        """Family -> chosen algorithm (``name`` and ``params``)."""
        return {family: ranking[0].algorithm for family, ranking in self.ranking_by_family.items()}


def _candidate_key(algorithm: dict[str, Any]) -> str:
    return json.dumps(algorithm, sort_keys=True)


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
            mean_rank=_mean_over_cells(ranks[key]),
            mean_value=_mean_over_cells(scores[key]),
            n_blocks=len(blocks),
        )
        for key in keys
    ]
    return sorted(
        ranked,
        # Rounded so that floating-point noise cannot break a tie.
        key=lambda c: (
            round(c.mean_rank, 9),
            -round(c.mean_value, 9),
            _candidate_key(c.algorithm),
        ),
    )


def _family_scores(
    records: list[ExperimentRecord], *, budget_name: str
) -> dict[str, dict[Block, float]]:
    scores: dict[str, dict[Block, float]] = defaultdict(dict)
    for cell, cell_records in group_by_cell(records).items():
        for record in cell_records:
            algorithm = record.experiment.algorithm
            key = _candidate_key(algorithm.to_dict())
            for run in record.runs:
                summary = load_budget_run_summary(
                    run.run_dir,
                    seed=run.seed,
                    algorithm_name=algorithm.name,
                    budget_name=budget_name,
                )
                if summary is None:
                    raise SelectionError(f"'{run.run_dir}' never reached '{budget_name}'.")
                if SELECTION_METRIC not in summary.pooled_validation_metrics:
                    raise SelectionError(
                        f"'{run.run_dir}' has no '{POOLED_VALIDATION_SPLIT}' metrics. "
                        "It was recorded by an older version and must be run again."
                    )
                if (cell, run.seed) in scores[key]:
                    raise SelectionError(
                        f"Candidate {key} was run twice for seed {run.seed} in the same cell."
                    )
                scores[key][cell, run.seed] = summary.pooled_validation_metrics[SELECTION_METRIC]
    return dict(scores)


def select_variants(
    records: list[ExperimentRecord], *, project: str, budget_name: str
) -> Selection:
    """Rank the candidates of each family present in ``records``."""
    rankings: dict[str, tuple[RankedCandidate, ...]] = {}
    seeds: set[int] = set()
    for family in SELECTABLE_FAMILIES:
        members = [r for r in records if r.experiment.algorithm.name in ALGORITHM_FAMILIES[family]]
        if not members:
            continue
        rankings[family] = tuple(rank_candidates(_family_scores(members, budget_name=budget_name)))
        seeds.update(run.seed for record in members for run in record.runs)
    if not rankings:
        raise SelectionError(f"Project '{project}' has no SACoaL or SACowaL experiments.")
    return Selection(
        project=project,
        budget_name=budget_name,
        seeds=tuple(sorted(seeds)),
        ranking_by_family=rankings,
    )


def write_selection(path: Path, selection: Selection) -> None:
    payload = {
        "schema_version": SCHEMA_VERSION,
        "project": selection.project,
        "budget": selection.budget_name,
        "metric": SELECTION_METRIC,
        "split": POOLED_VALIDATION_SPLIT,
        "rule": SELECTION_RULE,
        "seeds": list(selection.seeds),
        "selected": selection.selected,
        "ranking": {
            family: [
                {
                    "algorithm": c.algorithm,
                    "mean_rank": c.mean_rank,
                    "mean_value": c.mean_value,
                    "n_blocks": c.n_blocks,
                }
                for c in ranking
            ]
            for family, ranking in selection.ranking_by_family.items()
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def read_selection(path: Path) -> Selection:
    """Load a file written by :func:`write_selection`.

    Raises:
        SelectionError: if the file is missing or is not a valid selection.
    """
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload["schema_version"] != SCHEMA_VERSION:
            raise SelectionError(f"'{path}' has an unsupported schema version.")
        return Selection(
            project=payload["project"],
            budget_name=payload["budget"],
            seeds=tuple(payload["seeds"]),
            ranking_by_family={
                family: tuple(RankedCandidate(**candidate) for candidate in ranking)
                for family, ranking in payload["ranking"].items()
            },
        )
    except (OSError, json.JSONDecodeError, KeyError, TypeError) as exc:
        raise SelectionError(f"'{path}' is not a readable selection file: {exc}") from exc


def check_final_comparison(selection: Selection, records: list[ExperimentRecord]) -> None:
    """Raise unless ``records`` are a fair final comparison for ``selection``:
    new seeds only, and every chosen variant run with its frozen parameters."""
    reused = sorted({run.seed for r in records for run in r.runs} & set(selection.seeds))
    if reused:
        raise SelectionError(
            f"Seeds {reused} were already used to choose the variants. "
            "Run the final comparison with new seeds."
        )
    for algorithm in selection.selected.values():
        found = [
            r.experiment.algorithm.to_dict()
            for r in records
            if r.experiment.algorithm.name == algorithm["name"]
        ]
        if not found:
            raise SelectionError(f"The chosen variant '{algorithm['name']}' was not run.")
        if any(_candidate_key(f) != _candidate_key(algorithm) for f in found):
            raise SelectionError(
                f"'{algorithm['name']}' was run with parameters other than the chosen ones: "
                f"{algorithm.get('params', {})}."
            )


def final_comparison_members(selection: Selection, present: list[str]) -> tuple[str, ...]:
    """``present`` without the variants that were not chosen."""
    chosen = {algorithm["name"] for algorithm in selection.selected.values()}
    dropped = {
        name for family in selection.selected for name in ALGORITHM_FAMILIES[family]
    } - chosen
    return tuple(name for name in present if name not in dropped)
