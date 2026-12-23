"""Scans a project's ``output/`` tree for successful experiments and runs.

Only ``output/`` is scanned: partial artifacts under ``error/`` are excluded
from formal comparison by construction (unsuccessful runs never reach
``output/``, per the queue lifecycle in Phase 8).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path

import yaml

from royalflushlab.config.schemas.experiment import ConcreteExperiment

UNRECORDED_INITIAL_WEIGHTS = "unrecorded"
"""Results from before the setting existed: only the coalition algorithms gave
every agent the same starting weights, so they must not join newer cells."""


@dataclass(frozen=True)
class RunRecord:
    seed: int
    run_dir: Path


@dataclass(frozen=True)
class ExperimentRecord:
    experiment_id: str
    experiment: ConcreteExperiment
    experiment_dir: Path
    runs: tuple[RunRecord, ...] = field(default_factory=tuple)


def scan_project(output_root: Path, project: str) -> list[ExperimentRecord]:
    """Discover every successfully completed experiment for ``project``.

    Directory shape:
    ``output_root/project/{algorithm}/{dataset}/n{agents:03d}/{experiment_id}/``
    """
    project_dir = output_root / project
    if not project_dir.exists():
        return []

    records: list[ExperimentRecord] = []
    for experiment_yaml in sorted(project_dir.glob("*/*/*/*/experiment.yml")):
        experiment_dir = experiment_yaml.parent
        raw = yaml.safe_load(experiment_yaml.read_text(encoding="utf-8"))
        # Retrospective: a completed run's topology choice cannot be undone
        # by re-validating it after the fact, so this must still load even
        # if it would now fail the (prospective-only) strict topology check
        # applied by `rfl expand`/`run`/`start` (see `from_dict`'s docstring).
        experiment = ConcreteExperiment.from_dict(raw, strict_topology=False)
        if "initial_weights" not in raw["training"]:
            training = replace(experiment.training, initial_weights=UNRECORDED_INITIAL_WEIGHTS)
            experiment = replace(experiment, training=training)

        runs = []
        for run_dir in sorted(experiment_dir.glob("run_seed*")):
            seed_str = run_dir.name.removeprefix("run_seed")
            if not seed_str.isdigit():
                continue
            runs.append(RunRecord(seed=int(seed_str), run_dir=run_dir))

        if runs:
            records.append(
                ExperimentRecord(
                    experiment_id=experiment.experiment_id,
                    experiment=experiment,
                    experiment_dir=experiment_dir,
                    runs=tuple(runs),
                )
            )
    return records
