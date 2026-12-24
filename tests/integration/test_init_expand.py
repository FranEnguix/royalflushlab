from __future__ import annotations

from pathlib import Path

import networkx as nx
import yaml
from typer.testing import CliRunner

from royalflushlab.cli import app
from royalflushlab.config.grid import GRID_SCHEMA_VERSION, parse_grid_document
from royalflushlab.config.schemas.experiment import ConcreteExperiment
from royalflushlab.topology.build import build_small_world

runner = CliRunner()


def test_init_writes_template_that_round_trips(tmp_path: Path) -> None:
    output = tmp_path / "experiment_grid.yml"
    result = runner.invoke(app, ["init", "--output", str(output)])
    assert result.exit_code == 0, result.output
    assert output.exists()

    raw = yaml.safe_load(output.read_text(encoding="utf-8"))
    assert raw["schema_version"] == GRID_SCHEMA_VERSION
    project, runtime, grid_raw = parse_grid_document(raw)
    assert project.name == "thesis_baselines"
    assert runtime.seeds() == list(range(42, 52))
    assert set(grid_raw) >= {
        "workload",
        "data_distribution",
        "num_agents",
        "training",
        "budgets",
        "algorithm",
    }


def test_init_refuses_overwrite_without_force(tmp_path: Path) -> None:
    output = tmp_path / "experiment_grid.yml"
    output.write_text("sentinel: true\n", encoding="utf-8")
    result = runner.invoke(app, ["init", "--output", str(output)])
    assert result.exit_code != 0
    assert output.read_text(encoding="utf-8") == "sentinel: true\n"


def test_init_force_overwrites(tmp_path: Path) -> None:
    output = tmp_path / "experiment_grid.yml"
    output.write_text("sentinel: true\n", encoding="utf-8")
    result = runner.invoke(app, ["init", "--output", str(output), "--force"])
    assert result.exit_code == 0
    assert "sentinel" not in output.read_text(encoding="utf-8")


def test_expand_authoritative_template_produces_every_combination(tmp_path: Path) -> None:
    # 2 workloads (dry_bean+mlp, fashion_mnist+cnn_small) x 3 data
    # distributions (iid, dirichlet 0.1, dirichlet 0.5) x 18 algorithms.
    grid_path = tmp_path / "experiment_grid.yml"
    runner.invoke(app, ["init", "--output", str(grid_path)])
    queue_dir = tmp_path / "queue"

    result = runner.invoke(app, ["expand", "--grid", str(grid_path), "--queue", str(queue_dir)])
    assert result.exit_code == 0, result.output

    files = sorted(queue_dir.glob("*.yml"))
    assert len(files) == 108
    assert "Warning" not in result.output

    algorithms_seen = set()
    datasets_seen = set()
    for file in files:
        raw = yaml.safe_load(file.read_text(encoding="utf-8"))
        experiment = ConcreteExperiment.from_dict(raw)
        assert experiment.filename() == file.name
        algorithms_seen.add(experiment.algorithm.name)
        datasets_seen.add(experiment.workload.dataset.name)
        # No round limit, anchors, merge keys, or sweep lists survive expansion.
        assert "round" not in raw
        for value in _walk_scalars(raw):
            assert not isinstance(value, list) or value == []
        # num_agents-/graph_diameter-derived formulas (consensus_iterations,
        # col's consensus_step_warmup_iterations, topology.k) must resolve
        # to concrete ints, never survive as an unresolved string.
        if isinstance(raw["algorithm"], dict):
            for param_value in raw["algorithm"].get("params", {}).values():
                assert not isinstance(param_value, str) or (
                    "num_agents" not in param_value
                    and "graph_diameter" not in param_value
                    and "num_edges" not in param_value
                )
        if "topology" in raw:
            assert isinstance(raw["topology"]["k"], int)
        if isinstance(raw["algorithm"], dict) and raw["algorithm"]["name"] == "col":
            # small_world(num_agents=10, k=4, p=0.2, seed=42)'s own diameter,
            # not a num_agents-scaled guess.
            expected_diameter = nx.diameter(build_small_world(10, k=4, p=0.2, seed=42))
            assert (
                raw["algorithm"]["params"]["consensus_step_warmup_iterations"] == expected_diameter
            )

    assert algorithms_seen == {
        "local",
        "centralized",
        "fedavg",
        "fedprox",
        "col",
        "cowl",
        "acol",
        "acowl",
        "sim_sacoal_kappa",
        "dis_sacoal_kappa",
        "sim_sacoal_tau",
        "dis_sacoal_tau",
        "sim_sacowal_kappa",
        "dis_sacowal_kappa",
        "sim_sacowal_tau",
        "dis_sacowal_tau",
        "random_sacoal",
        "random_sacowal",
    }
    assert datasets_seen == {"dry_bean", "fashion_mnist"}

    # local and centralized never carry a topology block.
    for file in files:
        raw = yaml.safe_load(file.read_text(encoding="utf-8"))
        if raw["algorithm"] in ("local", "centralized") or (
            isinstance(raw["algorithm"], dict) and raw["algorithm"]["name"] in ("fedavg", "fedprox")
        ):
            assert "topology" not in raw


def _walk_scalars(node: object) -> list[object]:
    if isinstance(node, dict):
        out: list[object] = []
        for v in node.values():
            out.extend(_walk_scalars(v))
        return out
    if isinstance(node, list):
        return [node]
    return [node]


def test_expand_is_transactional_on_invalid_combination(tmp_path: Path) -> None:
    grid_path = tmp_path / "grid.yml"
    grid_path.write_text(
        yaml.safe_dump(_bad_grid_dict()),
        encoding="utf-8",
    )
    queue_dir = tmp_path / "queue"
    result = runner.invoke(app, ["expand", "--grid", str(grid_path), "--queue", str(queue_dir)])
    assert result.exit_code != 0
    assert not queue_dir.exists() or list(queue_dir.glob("*.yml")) == []


def test_expand_skip_invalid_writes_valid_combinations(tmp_path: Path) -> None:
    grid_path = tmp_path / "grid.yml"
    grid_path.write_text(yaml.safe_dump(_bad_grid_dict()), encoding="utf-8")
    queue_dir = tmp_path / "queue"
    result = runner.invoke(
        app, ["expand", "--grid", str(grid_path), "--queue", str(queue_dir), "--skip-invalid"]
    )
    assert result.exit_code == 0, result.output
    files = list(queue_dir.glob("*.yml"))
    assert len(files) == 1
    assert "Skipped 1 invalid combination" in result.output


def _bad_grid_dict() -> dict:
    return {
        "schema_version": 1,
        "project": {"name": "proj", "description": "d"},
        "runtime": {"device": "cpu", "base_seed": 1, "runs": 1},
        "grid": {
            "workload": [
                {
                    "dataset": {"name": "dry_bean", "train_split": 0.8},
                    "model": {"name": "mlp64_32"},
                },
            ],
            "data_distribution": {"name": "iid"},
            "num_agents": 5,
            "training": {
                "local_epochs": 1,
                "optimizer": "adam",
                "loss": "cross_entropy",
                "lr": 0.001,
                "weight_decay": 0.0,
                "batch_size": 16,
            },
            "budgets": {
                "training_examples": 10,
                "algorithm_time_seconds": 1.0,
                "communication_bytes": 100,
                "message_count": 10,
            },
            "algorithm": ["local", "not_a_real_algorithm"],
        },
    }
