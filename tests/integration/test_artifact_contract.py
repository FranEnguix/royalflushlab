"""Schema/invariant tests for every artifact produced by ``execute_run``.

Uses a hermetic, tiny synthetic dataset (monkeypatched into the loader seam)
so no network access or real dataset download is required.
"""

from __future__ import annotations

import csv
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from royalflushlab.artifacts.checkpoints import CHECKPOINT_KIND_BY_BUDGET
from royalflushlab.config.schemas.evaluation_policy import EvaluationPolicy
from royalflushlab.config.schemas.experiment import ConcreteExperiment
from royalflushlab.data.base import ClassInfo, DatasetBundle
from royalflushlab.registries.algorithms import get_algorithm_info

RING_TOPOLOGY = {"source": "generated", "seed_policy": "fixed", "name": "ring", "seed": 1}

TINY_BUDGETS = {
    "training_examples": 1,
    "algorithm_time_seconds": 0.001,
    "communication_bytes": 1,
    "message_count": 1,
}


def _fake_bundle(*_args: object, **_kwargs: object) -> DatasetBundle:
    generator = torch.Generator().manual_seed(0)
    n_train, n_test, num_classes = 200, 60, 3
    return DatasetBundle(
        train_features=torch.randn(n_train, 4, generator=generator),
        train_labels=torch.randint(0, num_classes, (n_train,), generator=generator),
        test_features=torch.randn(n_test, 4, generator=generator),
        test_labels=torch.randint(0, num_classes, (n_test,), generator=generator),
        classes=tuple(ClassInfo(class_id=i, class_label=f"C{i}") for i in range(num_classes)),
        input_shape=(4,),
    )


def _experiment(
    algorithm: object, topology: dict | None = None, *, budgets: dict | None = None
) -> ConcreteExperiment:
    raw: dict = {
        "schema_version": 1,
        "experiment_id": "contract-test",
        "project": {"name": "contract", "description": "d"},
        "runtime": {"device": "cpu", "base_seed": 1, "runs": 1},
        "workload": {
            "dataset": {"name": "dry_bean", "train_split": 0.8},
            "model": {"name": "mlp4"},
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
        "budgets": budgets if budgets is not None else TINY_BUDGETS,
        "algorithm": algorithm,
        "evaluation_policy": EvaluationPolicy.default().to_dict(),
    }
    if topology is not None:
        raw["topology"] = topology
    return ConcreteExperiment.from_dict(raw)


def _run(
    tmp_path: Path, algorithm: object, topology: dict | None = None, *, budgets: dict | None = None
) -> Path:
    experiment = _experiment(algorithm, topology, budgets=budgets)
    run_dir = tmp_path / "run_seed42"
    graphs_dir = tmp_path / "graphs"
    with patch("royalflushlab.artifacts.run_executor.load_dataset_bundle", _fake_bundle):
        from royalflushlab.artifacts.run_executor import execute_run

        execute_run(
            experiment,
            seed=42,
            run_dir=run_dir,
            graphs_dir=graphs_dir,
            enable_carbon_tracking=False,
        )
    return run_dir


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _coalition_algorithm(name: str) -> dict:
    params = {
        "consensus_iterations": 1,
        "bootstrap_epochs": 1,
        "similarity_function": "cosine",
        "intra_coalition_probability": 0.8,
    }
    if "sacoal" in name:
        params["consensus_step_warmup_iterations"] = 1
    if name.endswith("kappa"):
        params["kappa"] = 0.5
    else:
        params["tau"] = 0.5
    return {"name": name, "params": params}


COALITION_ALGORITHM_NAMES = [
    "sim_sacoal_kappa",
    "dis_sacoal_kappa",
    "sim_sacoal_tau",
    "dis_sacoal_tau",
    "sim_sacowal_kappa",
    "dis_sacowal_kappa",
    "sim_sacowal_tau",
    "dis_sacowal_tau",
]

ALGORITHMS = [
    ("local", "local", None),
    ("fedavg", "fedavg", None),
    (
        "col",
        {
            "name": "col",
            "params": {"consensus_iterations": 1, "consensus_step_warmup_iterations": 1},
        },
        RING_TOPOLOGY,
    ),
    (
        "acol",
        {
            "name": "acol",
            "params": {"consensus_iterations": 1, "consensus_step_warmup_iterations": 1},
        },
        RING_TOPOLOGY,
    ),
    (
        "swans",
        {
            "name": "swans",
            "params": {
                "consensus_iterations": 1,
                "distance_sensitivity": 1.0,
                "minimum_exchange_probability": 0.5,
            },
        },
        RING_TOPOLOGY,
    ),
    *((name, _coalition_algorithm(name), RING_TOPOLOGY) for name in COALITION_ALGORITHM_NAMES),
]


@pytest.fixture(params=ALGORITHMS, ids=[a[0] for a in ALGORITHMS])
def run_dir(request: pytest.FixtureRequest, tmp_path: Path) -> tuple[str, Path]:
    label, algorithm, topology = request.param
    return label, _run(tmp_path, algorithm, topology)


def test_no_csv_is_compressed(run_dir: tuple[str, Path]) -> None:
    _, path = run_dir
    for csv_file in path.rglob("*.csv*"):
        assert csv_file.suffix == ".csv"


def test_exactly_one_run_summary_row(run_dir: tuple[str, Path]) -> None:
    _, path = run_dir
    rows = _read_csv(path / "common" / "run_summary.csv")
    assert len(rows) == 1


def test_consensus_iteration_populated_for_sync_algorithm(run_dir: tuple[str, Path]) -> None:
    # col's atomic action is a whole round (train + H sweeps), so even the
    # ultra-tiny shared TINY_BUDGETS fixture always completes at least one
    # round and its consensus_iteration (= H) is populated.
    label, path = run_dir
    if label != "col":
        pytest.skip("only col is checked against the shared tiny-budget fixture here")
    timings_rows = _read_csv(path / "common" / "timings.csv")
    populated = [r["consensus_iteration"] for r in timings_rows if r["consensus_iteration"] != ""]
    assert populated, "expected at least one non-empty consensus_iteration value"
    assert all(int(v) == 1 for v in populated)  # consensus_iterations=1 in the col fixture


def test_consensus_iteration_populated_for_async_algorithm(tmp_path: Path) -> None:
    # acol's atomic action is one interaction; TINY_BUDGETS crosses training_examples
    # after the very first training action, before any interaction ever runs, so
    # this needs its own, slightly larger budget to actually reach interactions.
    # consensus_iterations=2 (not 1) so a mid-round interaction (record_type
    # "consensus_iteration", count=1) is distinct from the round-completing one
    # (record_type "local_round", count=2) -- with consensus_iterations=1 every
    # interaction immediately completes its round, so no "consensus_iteration"
    # record_type row with a populated value would ever occur.
    algorithm = {
        "name": "acol",
        "params": {"consensus_iterations": 2, "consensus_step_warmup_iterations": 1},
    }
    budgets = {
        "training_examples": 50,
        "algorithm_time_seconds": 3.0,
        "communication_bytes": 100_000,
        "message_count": 50,
    }
    path = _run(tmp_path, algorithm, RING_TOPOLOGY, budgets=budgets)
    timings_rows = _read_csv(path / "common" / "timings.csv")

    mid_round = [
        r for r in timings_rows if r["record_type"] == "consensus_iteration" and r["agent_id"]
    ]
    mid_round_values = [
        r["consensus_iteration"] for r in mid_round if r["consensus_iteration"] != ""
    ]
    assert mid_round_values, (
        "expected a populated consensus_iteration on a mid-round interaction row"
    )
    assert all(int(v) == 1 for v in mid_round_values)

    round_end = [r for r in timings_rows if r["record_type"] == "local_round"]
    round_end_values = [
        r["consensus_iteration"] for r in round_end if r["consensus_iteration"] != ""
    ]
    assert round_end_values, "expected a populated consensus_iteration on a round-completion row"
    assert all(int(v) == 2 for v in round_end_values)  # consensus_iterations=2 in this test


def test_training_time_is_independent_of_algorithm_time(run_dir: tuple[str, Path]) -> None:
    _, path = run_dir
    row = _read_csv(path / "common" / "run_summary.csv")[0]
    training_time = float(row["training_time_seconds"])
    algorithm_time = float(row["algorithm_time_seconds"])
    # Training happened (every algorithm here trains at least one agent/model)
    # and is a real subset of algorithm time, not a copy of it.
    assert training_time > 0.0
    assert training_time <= algorithm_time
    assert training_time != algorithm_time


def test_every_agent_has_minimum_ten_train_samples(run_dir: tuple[str, Path]) -> None:
    _, path = run_dir
    rows = _read_csv(path / "common" / "data_partition.csv")
    totals: dict[str, int] = {}
    for row in rows:
        if row["partition_scope"] == "agent" and row["split"] == "train":
            totals[row["agent_id"]] = totals.get(row["agent_id"], 0) + int(row["num_samples"])
    assert totals, "expected at least one agent train row"
    assert all(total >= 10 for total in totals.values())


def test_every_metric_row_joins_to_a_timings_evaluation_row(run_dir: tuple[str, Path]) -> None:
    _, path = run_dir
    timings_rows = _read_csv(path / "common" / "timings.csv")
    eval_checkpoint_ids = {
        row["checkpoint_id"] for row in timings_rows if row["record_type"] == "evaluation"
    }
    for filename in ("agent_metrics.csv", "global_metrics.csv"):
        rows = _read_csv(path / "common" / filename)
        assert rows, f"{filename} should not be empty"
        for row in rows:
            assert row["checkpoint_id"] in eval_checkpoint_ids


def test_evaluated_at_matches_timings_finished_at(run_dir: tuple[str, Path]) -> None:
    _, path = run_dir
    timings_rows = _read_csv(path / "common" / "timings.csv")
    finished_at_by_checkpoint = {
        row["checkpoint_id"]: row["finished_at_utc"]
        for row in timings_rows
        if row["record_type"] == "evaluation"
    }
    rows = _read_csv(path / "common" / "agent_metrics.csv")
    for row in rows:
        assert row["evaluated_at_utc"] == finished_at_by_checkpoint[row["checkpoint_id"]]


def test_every_message_type_has_a_model_sizes_entry(run_dir: tuple[str, Path]) -> None:
    _, path = run_dir
    model_size_types = {
        row["type"] for row in _read_csv(path / "communication" / "model_sizes.csv")
    }
    messages = _read_csv(path / "communication" / "messages.csv")
    for row in messages:
        assert row["type"] in model_size_types


def test_message_sender_recipient_are_valid_ids(run_dir: tuple[str, Path]) -> None:
    _, path = run_dir
    valid = {"a1", "a2", "a3", "server", "centralized"}
    messages = _read_csv(path / "communication" / "messages.csv")
    for row in messages:
        assert row["sender"] in valid
        assert row["recipient"] in valid


def test_message_index_unique_increasing_and_consecutive(run_dir: tuple[str, Path]) -> None:
    _, path = run_dir
    messages = _read_csv(path / "communication" / "messages.csv")
    indices = [int(row["message_index"]) for row in messages]
    assert indices == list(range(1, len(indices) + 1))


def test_every_evaluation_scores_every_agent_on_its_own_data(run_dir: tuple[str, Path]) -> None:
    _, path = run_dir
    rows = _read_csv(path / "common" / "own_accuracy.csv")
    timings = _read_csv(path / "common" / "timings.csv")
    partition = _read_csv(path / "common" / "data_partition.csv")
    evaluations = {r["checkpoint_id"] for r in timings if r["record_type"] == "evaluation"}
    agents = {r["agent_id"] for r in partition if r["partition_scope"] == "agent"}
    scored = [(r["checkpoint_id"], r["agent_id"]) for r in rows]
    assert sorted(scored) == sorted((e, a) for e in evaluations for a in agents)
    assert all(0.0 <= float(r["own_accuracy"]) <= 1.0 for r in rows)


def test_confusion_matrices_are_square_and_sum_to_num_samples(run_dir: tuple[str, Path]) -> None:
    import json

    _, path = run_dir
    rows = _read_csv(path / "common" / "confusion_matrices.csv")
    assert rows, "expected at least one confusion matrix (budget/best/last checkpoints)"
    for row in rows:
        assert row["evaluation_scope"] == "global"
        assert row["split"] == "test"
        class_ids = json.loads(row["class_ids_json"])
        matrix = json.loads(row["matrix_json"])
        assert len(matrix) == len(class_ids)
        assert all(len(r) == len(class_ids) for r in matrix)
        assert sum(sum(r) for r in matrix) == int(row["num_samples"])


def test_every_checkpoint_manifest_filename_exists(run_dir: tuple[str, Path]) -> None:
    _, path = run_dir
    manifest_rows = _read_csv(path / "checkpoints" / "checkpoint_manifest.csv")
    assert manifest_rows
    for row in manifest_rows:
        assert (path / "checkpoints" / row["filename"]).exists()


def test_every_owner_has_required_manifest_kinds(run_dir: tuple[str, Path]) -> None:
    label, path = run_dir
    manifest_rows = _read_csv(path / "checkpoints" / "checkpoint_manifest.csv")
    # Every ALGORITHMS entry's label is exactly its registry key.
    applicable = get_algorithm_info(label).applicable_budgets
    kinds_by_owner: dict[str, set[str]] = {}
    for row in manifest_rows:
        kinds_by_owner.setdefault(row["model_owner_id"], set()).add(row["checkpoint_kind"])
    assert kinds_by_owner
    for owner, kinds in kinds_by_owner.items():
        assert "best" in kinds, (owner, kinds)
        assert "last" in kinds, (owner, kinds)
        for budget_kind in applicable:
            expected_kind = CHECKPOINT_KIND_BY_BUDGET[budget_kind]
            assert expected_kind in kinds, (owner, expected_kind, kinds)


def test_local_has_no_communication_budget_manifest_rows(tmp_path: Path) -> None:
    path = _run(tmp_path, "local")
    manifest_rows = _read_csv(path / "checkpoints" / "checkpoint_manifest.csv")
    kinds = {row["checkpoint_kind"] for row in manifest_rows}
    assert "communication_bytes" not in kinds
    assert "message_count" not in kinds


def test_local_messages_csv_has_only_header(tmp_path: Path) -> None:
    path = _run(tmp_path, "local")
    rows = _read_csv(path / "communication" / "messages.csv")
    assert rows == []


def test_neighbors_csv_present_only_for_topology_algorithms(run_dir: tuple[str, Path]) -> None:
    label, path = run_dir
    neighbors_path = path / "common" / "neighbors.csv"
    if get_algorithm_info(label).requires_topology:
        assert neighbors_path.exists()
        rows = _read_csv(neighbors_path)
        assert {row["change_type"] for row in rows} == {"initial"}
        assert len(rows) == 3
    else:
        assert not neighbors_path.exists()
