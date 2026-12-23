from __future__ import annotations

from pathlib import Path

import yaml

from royalflushlab.analysis.scan import UNRECORDED_INITIAL_WEIGHTS, scan_project
from royalflushlab.config.schemas.evaluation_policy import EvaluationPolicy
from tests.unit.analysis._helpers import build_experiment, populate_output_tree


def test_scan_finds_completed_experiment(tmp_path: Path) -> None:
    output_root = tmp_path / "output"
    experiment = build_experiment("exp-1", algorithm="local")
    populate_output_tree(output_root, tmp_path / "graphs", experiment, seeds=[1, 2])

    records = scan_project(output_root, "analyzetest")
    assert len(records) == 1
    assert records[0].experiment_id == "exp-1"
    assert {r.seed for r in records[0].runs} == {1, 2}


def test_scan_returns_empty_for_missing_project(tmp_path: Path) -> None:
    records = scan_project(tmp_path / "output", "does-not-exist")
    assert records == []


def test_scan_finds_multiple_algorithms(tmp_path: Path) -> None:
    output_root = tmp_path / "output"
    graphs_dir = tmp_path / "graphs"
    populate_output_tree(
        output_root, graphs_dir, build_experiment("exp-a", algorithm="local"), seeds=[1]
    )
    populate_output_tree(
        output_root, graphs_dir, build_experiment("exp-b", algorithm="fedavg"), seeds=[1]
    )

    records = scan_project(output_root, "analyzetest")
    assert {r.experiment.algorithm.name for r in records} == {"local", "fedavg"}


def test_scan_loads_a_historical_degenerate_small_world_experiment(tmp_path: Path) -> None:
    # Regression: a real user's completed run used small_world with k=4,
    # num_agents=5 -- a config that (correctly) fails the strict check now
    # applied by rfl expand/run/start, since it is actually a complete
    # graph. rfl analyze must still be able to load and describe that
    # historical run rather than crash on reload; only *new* experiment
    # creation is gated by the strict check.
    output_root = tmp_path / "output"
    experiment_dir = output_root / "analyzetest" / "col" / "dry_bean" / "n005" / "exp-degenerate"
    (experiment_dir / "run_seed1").mkdir(parents=True)
    raw = {
        "schema_version": 1,
        "experiment_id": "exp-degenerate",
        "project": {"name": "analyzetest", "description": "d"},
        "runtime": {"device": "cpu", "base_seed": 1, "runs": 1},
        "workload": {
            "dataset": {"name": "dry_bean", "train_split": 0.8},
            "model": {"name": "mlp4"},
        },
        "data_distribution": {"name": "iid"},
        "num_agents": 5,
        "training": {
            "local_epochs": 1,
            "optimizer": "adam",
            "loss": "cross_entropy",
            "lr": 0.01,
            "weight_decay": 0.0,
            "batch_size": 8,
        },
        "budgets": {
            "training_examples": 10,
            "algorithm_time_seconds": 1.0,
            "communication_bytes": 100,
            "message_count": 10,
        },
        "topology": {
            "source": "generated",
            "seed_policy": "fixed",
            "name": "small_world",
            "k": 4,
            "p": 0.2,
            "seed": 2026,
        },
        "algorithm": {
            "name": "col",
            "params": {"consensus_iterations": 5, "consensus_step_warmup_iterations": 2},
        },
        "evaluation_policy": EvaluationPolicy.default().to_dict(),
    }
    (experiment_dir / "experiment.yml").write_text(yaml.safe_dump(raw), encoding="utf-8")

    records = scan_project(output_root, "analyzetest")
    assert len(records) == 1
    assert records[0].experiment.topology is not None
    assert records[0].experiment.topology.k == 4
    # It also predates the initial_weights setting, so it must not be mistaken
    # for a run in which every agent started from the same weights.
    assert records[0].experiment.training.initial_weights == UNRECORDED_INITIAL_WEIGHTS
