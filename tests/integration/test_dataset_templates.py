from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml
from typer.testing import CliRunner

from royalflushlab.cli import app

runner = CliRunner()

STUDY_VALUES = {
    "dry_bean": ("mlp64_32", 16, 36_000_000, 26),
    "fashion_mnist": ("cnn_small", 32, 410_000_000, 260),
    "cifar10": ("resnet8_gn", 32, 840_000_000, 410),
}


def _write_grid(tmp_path: Path, dataset: str) -> Path:
    path = tmp_path / f"{dataset}.yml"
    result = runner.invoke(app, ["init", "--dataset", dataset, "--output", str(path)])
    assert result.exit_code == 0, result.output
    return path


@pytest.mark.parametrize("dataset", STUDY_VALUES)
def test_dataset_template_has_the_study_budgets(tmp_path: Path, dataset: str) -> None:
    path = _write_grid(tmp_path, dataset)
    assert "$" not in path.read_text(encoding="utf-8")

    grid = yaml.safe_load(path.read_text(encoding="utf-8"))["grid"]
    model, batch_size, communication_bytes, seconds = STUDY_VALUES[dataset]

    assert [w["dataset"]["name"] for w in grid["workload"]] == [dataset]
    assert grid["workload"][0]["model"]["name"] == model
    assert grid["training"]["batch_size"] == batch_size
    assert grid["budgets"] == {
        "training_passes": 150,
        "algorithm_time_seconds": seconds,
        "communication_bytes": communication_bytes,
        "message_count": 2700,
    }


@pytest.mark.parametrize("dataset", STUDY_VALUES)
def test_dataset_template_expands_to_the_final_comparison(tmp_path: Path, dataset: str) -> None:
    path = _write_grid(tmp_path, dataset)
    queue = tmp_path / "queue"
    result = runner.invoke(app, ["expand", "--grid", str(path), "--queue", str(queue)])
    assert result.exit_code == 0, result.output
    assert "Warning" not in result.output

    experiments = [yaml.safe_load(f.read_text(encoding="utf-8")) for f in queue.glob("*.yml")]
    # 7 algorithms with a network x 3 distributions x 2 agent counts x 2 networks,
    # plus 4 without one x 3 x 2.
    assert len(experiments) == 108
    assert len({_algorithm(e) for e in experiments}) == 11
    assert {e["num_agents"] for e in experiments} == {10, 20}
    assert {e["topology"]["name"] for e in experiments if "topology" in e} == {
        "small_world",
        "complete",
    }
    # A single drawing of a small world network would decide the conclusions.
    assert {
        (e["topology"]["name"], e["topology"]["seed_policy"])
        for e in experiments
        if "topology" in e
    } == {("small_world", "per_run"), ("complete", "fixed")}
    assert {e["runtime"]["runs"] for e in experiments} == {10}


def _algorithm(experiment: dict[str, Any]) -> str:
    algorithm = experiment["algorithm"]
    return str(algorithm if isinstance(algorithm, str) else algorithm["name"])


def test_unknown_dataset_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "grid.yml"
    result = runner.invoke(app, ["init", "--dataset", "mnist", "--output", str(path)])
    assert result.exit_code != 0
    assert not path.exists()
