"""Synchronous and asynchronous algorithms get the same training and communication."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
import torch

from royalflushlab.analysis.aggregate import RunSummary, load_budget_run_summary
from tests.unit.analysis._helpers import build_experiment, populate_output_tree

PASSES = 8
NUM_AGENTS = 5
COMPLETE = {"source": "generated", "seed_policy": "fixed", "name": "complete"}
BUDGETS = {
    "training_passes": PASSES,
    "algorithm_time_seconds": 0.001,
    "communication_bytes": 1,
    "message_count": 1,
}


def _run(
    tmp_path: Path, name: str, *, iterations: int | None = None, lr: float | None = None
) -> tuple[Path, RunSummary]:
    algorithm: dict[str, object] = {"name": name}
    if iterations is not None:
        algorithm["params"] = {"consensus_iterations": iterations}
    if lr is not None:
        algorithm["lr"] = lr
    experiment_dir = populate_output_tree(
        tmp_path / f"{name}-{lr}",
        tmp_path / "graphs",
        build_experiment(
            f"exp-{name}",
            algorithm=algorithm,
            topology=COMPLETE if iterations is not None else None,
            num_agents=NUM_AGENTS,
            budgets=BUDGETS,
        ),
        seeds=[1],
    )
    run_dir = experiment_dir / "run_seed1"
    summary = load_budget_run_summary(
        run_dir, seed=1, algorithm_name=name, budget_name="training_examples"
    )
    assert summary is not None
    return run_dir, summary


def _examples(run_dir: Path, summary: RunSummary) -> tuple[int, int]:
    """Examples processed when the budget was reached, and the target."""
    manifest = pd.read_csv(run_dir / "checkpoints" / "checkpoint_manifest.csv")
    row = manifest[
        (manifest["checkpoint_id"] == summary.checkpoint_id)
        & (manifest["checkpoint_kind"] == "training_work")
    ].iloc[0]
    return int(row["checkpoint_actual"]), int(row["checkpoint_target"])


@pytest.mark.parametrize("name", ["local", "centralized", "fedavg"])
def test_round_based_algorithms_stop_exactly_on_the_budget(tmp_path: Path, name: str) -> None:
    actual, target = _examples(*_run(tmp_path, name))
    assert actual == target
    assert target % PASSES == 0


def test_matched_iterations_send_a_similar_amount(tmp_path: Path) -> None:
    # A complete graph of 5 agents has 10 connections: 2 * 10 // 5 = 4.
    sync_dir, sync = _run(tmp_path, "cowl", iterations=2)
    async_dir, asynchronous = _run(tmp_path, "acowl", iterations=4)

    sync_actual, target = _examples(sync_dir, sync)
    async_actual, _ = _examples(async_dir, asynchronous)

    assert sync_actual == target
    assert target <= async_actual <= target + target // (PASSES * NUM_AGENTS) + 1
    # The asynchronous run stops between two consensus phases of some agents.
    assert asynchronous.model_bytes == pytest.approx(sync.model_bytes, rel=0.15)


def test_learning_rate_of_the_algorithm_is_the_one_used(tmp_path: Path) -> None:
    def server_weights(lr: float | None) -> torch.Tensor:
        run_dir, _ = _run(tmp_path, "fedavg", lr=lr)
        manifest = pd.read_csv(run_dir / "checkpoints" / "checkpoint_manifest.csv")
        filename = manifest[manifest["checkpoint_kind"] == "training_work"]["filename"].iloc[0]
        state = torch.load(run_dir / "checkpoints" / filename)
        return torch.cat([state[key].reshape(-1) for key in sorted(state)])

    shared = server_weights(None)  # training.lr is 0.01 in the helper
    assert torch.equal(server_weights(0.01), shared)
    assert not torch.allclose(server_weights(0.1), shared)


@pytest.mark.parametrize("name", ["cowl", "acowl"])
def test_every_algorithm_is_evaluated_once_per_pass(tmp_path: Path, name: str) -> None:
    run_dir, summary = _run(tmp_path, name, iterations=2)

    timings = pd.read_csv(run_dir / "common" / "timings.csv")
    evaluations = timings[timings["record_type"] == "evaluation"]
    at_round_end = evaluations["evaluation_reason"].isin(["round_end", "round_end_and_budget"])
    assert PASSES - 1 <= at_round_end.sum() <= PASSES + 1

    # The budget is still scored at the first action that reaches it.
    reached = evaluations[evaluations["checkpoint_id"] == summary.checkpoint_id].iloc[0]
    actions = timings[timings["record_type"] != "evaluation"]
    _, target = _examples(run_dir, summary)
    first = actions[actions["cumulative_training_samples"] >= target].iloc[0]
    assert reached["cumulative_training_samples"] == first["cumulative_training_samples"]
    assert reached["cumulative_message_count"] == first["cumulative_message_count"]
