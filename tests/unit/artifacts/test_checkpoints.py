from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from royalflushlab.artifacts.checkpoints import CheckpointManager


def test_budget_checkpoint_writes_one_physical_file(tmp_path: Path) -> None:
    manager = CheckpointManager(tmp_path, "run_seed1")
    model = nn.Linear(2, 2)
    manager.record_budget_checkpoint(
        owner_id="a1",
        budget_name="training_examples",
        checkpoint_id="e000001",
        model=model,
        target=10,
        actual=10,
        global_round=1,
        local_round=None,
        consensus_iteration=None,
    )
    assert (tmp_path / "checkpoint__e000001__a1.pt").exists()
    assert len(manager.manifest_rows) == 1
    assert manager.manifest_rows[0]["checkpoint_kind"] == "training_work"


def test_multiple_kinds_sharing_a_checkpoint_id_reuse_one_physical_file(tmp_path: Path) -> None:
    manager = CheckpointManager(tmp_path, "run_seed1")
    model = nn.Linear(2, 2)
    manager.record_budget_checkpoint(
        owner_id="a1",
        budget_name="training_examples",
        checkpoint_id="e000001",
        model=model,
        target=10,
        actual=10,
        global_round=1,
        local_round=None,
        consensus_iteration=None,
    )
    manager.record_budget_checkpoint(
        owner_id="a1",
        budget_name="message_count",
        checkpoint_id="e000001",
        model=model,
        target=5,
        actual=5,
        global_round=1,
        local_round=None,
        consensus_iteration=None,
    )
    files = list(tmp_path.glob("*.pt"))
    assert len(files) == 1
    assert len(manager.manifest_rows) == 2
    assert manager.manifest_rows[0]["filename"] == manager.manifest_rows[1]["filename"]
    assert {r["checkpoint_kind"] for r in manager.manifest_rows} == {
        "training_work",
        "message_count",
    }


def test_best_candidate_tie_break_keeps_earlier(tmp_path: Path) -> None:
    manager = CheckpointManager(tmp_path, "run_seed1")
    model_1 = nn.Linear(2, 2)
    with torch.no_grad():
        model_1.weight.fill_(1.0)
    model_2 = nn.Linear(2, 2)
    with torch.no_grad():
        model_2.weight.fill_(2.0)

    manager.consider_best(
        owner_id="a1",
        checkpoint_id="e000001",
        model=model_1,
        validation_f1_macro=0.5,
        global_round=1,
        local_round=None,
        consensus_iteration=None,
    )
    # Exact tie: the later candidate must NOT replace the earlier one.
    manager.consider_best(
        owner_id="a1",
        checkpoint_id="e000002",
        model=model_2,
        validation_f1_macro=0.5,
        global_round=2,
        local_round=None,
        consensus_iteration=None,
    )
    manager.finalize_best()
    best_row = next(r for r in manager.manifest_rows if r["checkpoint_kind"] == "best")
    assert best_row["checkpoint_id"] == "e000001"


def test_best_candidate_strict_improvement_replaces(tmp_path: Path) -> None:
    manager = CheckpointManager(tmp_path, "run_seed1")
    model_1 = nn.Linear(2, 2)
    model_2 = nn.Linear(2, 2)

    manager.consider_best(
        owner_id="a1",
        checkpoint_id="e000001",
        model=model_1,
        validation_f1_macro=0.5,
        global_round=1,
        local_round=None,
        consensus_iteration=None,
    )
    manager.consider_best(
        owner_id="a1",
        checkpoint_id="e000002",
        model=model_2,
        validation_f1_macro=0.9,
        global_round=2,
        local_round=None,
        consensus_iteration=None,
    )
    manager.finalize_best()
    best_row = next(r for r in manager.manifest_rows if r["checkpoint_kind"] == "best")
    assert best_row["checkpoint_id"] == "e000002"
    assert best_row["selection_metric_value"] == 0.9
    assert best_row["selection_split"] == "validation"
    assert best_row["selection_metric_name"] == "f1_macro"


def test_last_checkpoint_recorded(tmp_path: Path) -> None:
    manager = CheckpointManager(tmp_path, "run_seed1")
    model = nn.Linear(2, 2)
    manager.record_last(
        owner_id="a1",
        checkpoint_id="e000005",
        model=model,
        global_round=5,
        local_round=None,
        consensus_iteration=None,
    )
    row = manager.manifest_rows[0]
    assert row["checkpoint_kind"] == "last"
    assert row["checkpoint_id"] == "e000005"
    assert (tmp_path / row["filename"]).exists()
