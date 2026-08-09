"""Shared hermetic fixtures for analysis tests: builds a small ``output/``
tree directly (bypassing the queue lifecycle) so tests stay fast (no
codecarbon overhead) while still exercising the real artifact schema.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import torch
import yaml

from royalflushlab.artifacts.classes import write_classes_csv
from royalflushlab.artifacts.run_executor import execute_run
from royalflushlab.config.schemas.evaluation_policy import EvaluationPolicy
from royalflushlab.config.schemas.experiment import ConcreteExperiment
from royalflushlab.data.base import ClassInfo, DatasetBundle

TINY_BUDGETS = {
    "training_examples": 1,
    "algorithm_time_seconds": 0.001,
    "communication_bytes": 1,
    "message_count": 1,
}
RING_TOPOLOGY = {"source": "generated", "seed_policy": "fixed", "name": "ring", "seed": 1}


def fake_bundle(*_args: object, **_kwargs: object) -> DatasetBundle:
    generator = torch.Generator().manual_seed(0)
    return DatasetBundle(
        train_features=torch.randn(80, 4, generator=generator),
        train_labels=torch.randint(0, 3, (80,), generator=generator),
        test_features=torch.randn(30, 4, generator=generator),
        test_labels=torch.randint(0, 3, (30,), generator=generator),
        classes=tuple(ClassInfo(class_id=i, class_label=f"C{i}") for i in range(3)),
        input_shape=(4,),
    )


def build_experiment(
    experiment_id: str,
    *,
    algorithm: object,
    topology: dict | None = None,
    num_agents: int = 3,
    budgets: dict | None = None,
    data_distribution: dict | None = None,
) -> ConcreteExperiment:
    raw: dict = {
        "schema_version": 1,
        "experiment_id": experiment_id,
        "project": {"name": "analyzetest", "description": "d"},
        "runtime": {"device": "cpu", "base_seed": 1, "runs": 1},
        "workload": {
            "dataset": {"name": "dry_bean", "train_split": 0.8},
            "model": {"name": "mlp4"},
        },
        "data_distribution": data_distribution
        if data_distribution is not None
        else {"name": "iid"},
        "num_agents": num_agents,
        "training": {
            "local_epochs": 1,
            "optimizer": "adam",
            "loss": "cross_entropy",
            "lr": 0.01,
            "weight_decay": 0.0,
            "batch_size": 8,
        },
        "budgets": budgets if budgets is not None else TINY_BUDGETS,
        "algorithm": algorithm,
        "evaluation_policy": EvaluationPolicy.default().to_dict(),
    }
    if topology is not None:
        raw["topology"] = topology
    return ConcreteExperiment.from_dict(raw)


def populate_output_tree(
    output_root: Path,
    graphs_dir: Path,
    experiment: ConcreteExperiment,
    *,
    seeds: list[int],
) -> Path:
    """Runs ``execute_run`` for every seed and assembles the exact
    ``output/`` directory shape ``scan_project`` expects, without going
    through the queue lifecycle (keeps hermetic tests fast: no codecarbon).
    """
    experiment_dir = (
        output_root
        / experiment.project.name
        / experiment.algorithm.name
        / experiment.workload.dataset.name
        / f"n{experiment.num_agents:03d}"
        / experiment.experiment_id
    )
    experiment_dir.mkdir(parents=True, exist_ok=True)
    (experiment_dir / "experiment.yml").write_text(
        yaml.safe_dump(experiment.to_dict()), encoding="utf-8"
    )

    with patch("royalflushlab.artifacts.run_executor.load_dataset_bundle", fake_bundle):
        classes = None
        for seed in seeds:
            run_dir = experiment_dir / f"run_seed{seed}"
            classes = execute_run(
                experiment,
                seed=seed,
                run_dir=run_dir,
                graphs_dir=graphs_dir,
                enable_carbon_tracking=False,
            )
    assert classes is not None
    write_classes_csv(experiment_dir / "classes.csv", classes)
    return experiment_dir
