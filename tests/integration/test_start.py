"""``start`` = expand + run, exercised end to end (Phase 8)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import torch
import yaml
from typer.testing import CliRunner

from royalflushlab.cli import app
from royalflushlab.data.base import ClassInfo, DatasetBundle

runner = CliRunner()


def _fake_bundle(*_args: object, **_kwargs: object) -> DatasetBundle:
    generator = torch.Generator().manual_seed(0)
    return DatasetBundle(
        train_features=torch.randn(60, 4, generator=generator),
        train_labels=torch.randint(0, 3, (60,), generator=generator),
        test_features=torch.randn(20, 4, generator=generator),
        test_labels=torch.randint(0, 3, (20,), generator=generator),
        classes=tuple(ClassInfo(class_id=i, class_label=f"C{i}") for i in range(3)),
        input_shape=(4,),
    )


def _minimal_grid() -> dict:
    return {
        "schema_version": 1,
        "project": {"name": "starttest", "description": "d"},
        "runtime": {"device": "cpu", "base_seed": 1, "runs": 1},
        "grid": {
            "workload": [
                {
                    "dataset": {"name": "dry_bean", "train_split": 0.8},
                    "model": {"name": "mlp4"},
                }
            ],
            "data_distribution": {"name": "iid"},
            "num_agents": 2,
            "training": {
                "local_epochs": 1,
                "optimizer": "adam",
                "loss": "cross_entropy",
                "lr": 0.01,
                "weight_decay": 0.0,
                "batch_size": 8,
            },
            "budgets": {
                "training_examples": 1,
                "algorithm_time_seconds": 0.001,
                "communication_bytes": 1,
                "message_count": 1,
            },
            "algorithm": ["local"],
        },
    }


def test_start_expands_and_runs_end_to_end(tmp_path: Path) -> None:
    grid_path = tmp_path / "experiment_grid.yml"
    grid_path.write_text(yaml.safe_dump(_minimal_grid()), encoding="utf-8")

    queue_dir = tmp_path / "queue"
    runtime_dir = tmp_path / "runtime"
    output_dir = tmp_path / "output"
    error_dir = tmp_path / "error"
    graphs_dir = tmp_path / "graphs"

    with patch("royalflushlab.artifacts.run_executor.load_dataset_bundle", _fake_bundle):
        result = runner.invoke(
            app,
            [
                "start",
                "--grid",
                str(grid_path),
                "--queue",
                str(queue_dir),
                "--runtime",
                str(runtime_dir),
                "--output",
                str(output_dir),
                "--error",
                str(error_dir),
                "--graphs",
                str(graphs_dir),
            ],
        )

    assert result.exit_code == 0, result.output
    assert list(queue_dir.glob("*.yml")) == []
    assert not any(runtime_dir.iterdir()) if runtime_dir.exists() else True

    completed = list(output_dir.glob("starttest/local/dry_bean/n002/*"))
    assert len(completed) == 1
    assert (completed[0] / "run_seed1").exists()
    assert not any(error_dir.iterdir()) if error_dir.exists() else True
