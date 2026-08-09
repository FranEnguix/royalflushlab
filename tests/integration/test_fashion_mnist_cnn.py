"""End-to-end check that the ``fashion_mnist`` dataset and the generic
``cnn_small`` model (already registered as compatible via
``registries/datasets.py``) actually work together through the real
execution pipeline, not just in isolation. Uses a hermetic, tiny synthetic
image bundle (monkeypatched into the loader seam) so no network access or
real dataset download is required here; the real dataset/cache is exercised
separately by the FashionMNIST smoke study.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import torch

from royalflushlab.config.schemas.evaluation_policy import EvaluationPolicy
from royalflushlab.config.schemas.experiment import ConcreteExperiment
from royalflushlab.data.base import ClassInfo, DatasetBundle

TINY_BUDGETS = {
    "training_examples": 5,
    "algorithm_time_seconds": 5.0,
    "communication_bytes": 1,
    "message_count": 1,
}


def _fake_fashion_mnist_bundle(*_args: object, **_kwargs: object) -> DatasetBundle:
    generator = torch.Generator().manual_seed(0)
    n_train, n_test, num_classes = 120, 40, 10
    return DatasetBundle(
        train_features=torch.rand(n_train, 1, 28, 28, generator=generator),
        train_labels=torch.randint(0, num_classes, (n_train,), generator=generator),
        test_features=torch.rand(n_test, 1, 28, 28, generator=generator),
        test_labels=torch.randint(0, num_classes, (n_test,), generator=generator),
        classes=tuple(ClassInfo(class_id=i, class_label=f"C{i}") for i in range(num_classes)),
        input_shape=(1, 28, 28),
    )


def _experiment() -> ConcreteExperiment:
    raw: dict = {
        "schema_version": 1,
        "experiment_id": "fashion-mnist-cnn-test",
        "project": {"name": "contract", "description": "d"},
        "runtime": {"device": "cpu", "base_seed": 1, "runs": 1},
        "workload": {
            "dataset": {"name": "fashion_mnist"},
            "model": {"name": "cnn_small", "dropout": 0.1},
        },
        "data_distribution": {"name": "iid"},
        "num_agents": 3,
        "training": {
            "local_epochs": 1,
            "optimizer": "adam",
            "loss": "cross_entropy",
            "lr": 0.01,
            "weight_decay": 0.0,
            "batch_size": 8,
        },
        "budgets": TINY_BUDGETS,
        "algorithm": "local",
        "evaluation_policy": EvaluationPolicy.default().to_dict(),
    }
    return ConcreteExperiment.from_dict(raw)


def test_fashion_mnist_dataset_is_compatible_with_cnn_small_model() -> None:
    # registries/datasets.py declares "cnn" among fashion_mnist's
    # compatible_model_families; ConcreteExperiment.from_dict must accept
    # this pairing without raising.
    experiment = _experiment()
    assert experiment.workload.dataset.name == "fashion_mnist"
    assert experiment.workload.model.name == "cnn_small"


def test_fashion_mnist_cnn_small_runs_end_to_end(tmp_path: Path) -> None:
    experiment = _experiment()
    run_dir = tmp_path / "run_seed1"
    graphs_dir = tmp_path / "graphs"

    with patch(
        "royalflushlab.artifacts.run_executor.load_dataset_bundle", _fake_fashion_mnist_bundle
    ):
        from royalflushlab.artifacts.run_executor import execute_run

        classes = execute_run(
            experiment,
            seed=1,
            run_dir=run_dir,
            graphs_dir=graphs_dir,
            enable_carbon_tracking=False,
        )

    assert len(classes) == 10
    assert (run_dir / "common" / "run_summary.csv").exists()
    manifest_rows = (run_dir / "checkpoints" / "checkpoint_manifest.csv").read_text(
        encoding="utf-8"
    )
    assert "last" in manifest_rows
    confusion = (run_dir / "common" / "confusion_matrices.csv").read_text(encoding="utf-8")
    assert "class_ids_json" in confusion  # header present, at least one evaluation ran
