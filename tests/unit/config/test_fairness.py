"""Expansion warnings, matched communication, and per-algorithm learning rates."""

from __future__ import annotations

from typing import Any

import pytest

from royalflushlab.config.errors import ConfigValidationError
from royalflushlab.config.fairness import fairness_warnings
from royalflushlab.config.grid import expand_grid
from royalflushlab.config.schemas.budgets import BudgetsConfig
from tests.unit.config.test_grid_expand import _minimal_grid

SMALL_WORLD = {
    "source": "generated",
    "seed_policy": "fixed",
    "name": "small_world",
    "k": 4,
    "p": 0.2,
    "seed": 42,
}
RING = {"source": "generated", "seed_policy": "fixed", "name": "ring"}
OTHER_BUDGETS = {"algorithm_time_seconds": 1.0, "communication_bytes": 1, "message_count": 1}


def _cowl_and_acowl(async_iterations: object) -> list[dict[str, Any]]:
    return [
        {"name": "cowl", "params": {"consensus_iterations": 3}},
        {"name": "acowl", "params": {"consensus_iterations": async_iterations}},
    ]


def _col(warmup: object = 5) -> dict[str, Any]:
    return {
        "name": "col",
        "params": {"consensus_iterations": 3, "consensus_step_warmup_iterations": warmup},
    }


def _warnings(algorithm: object, topology: dict[str, Any], num_agents: int) -> list[str]:
    result = expand_grid(
        _minimal_grid(algorithm=algorithm, topology=topology, num_agents=num_agents)
    )
    assert not result.skipped, result.skipped
    return fairness_warnings(result.valid)


def test_equal_iterations_are_reported_as_unmatched() -> None:
    (warning,) = _warnings(_cowl_and_acowl(3), SMALL_WORLD, 10)
    assert "ACowL: 6; CowL: 12" in warning


def test_num_edges_expression_matches_communication() -> None:
    assert _warnings(_cowl_and_acowl("3 * num_edges // num_agents"), SMALL_WORLD, 10) == []


@pytest.mark.parametrize(("num_agents", "expected"), [(6, 1), (5, 0)])
def test_col_warns_only_where_it_oscillates(num_agents: int, expected: int) -> None:
    warnings = _warnings(_col(), RING, num_agents)
    assert len([w for w in warnings if "never converges" in w]) == expected


def test_per_run_topology_is_accepted_without_a_diameter() -> None:
    result = expand_grid(
        _minimal_grid(
            algorithm=[_col("num_agents"), *_cowl_and_acowl("3 * num_edges // num_agents")],
            topology={**SMALL_WORLD, "seed_policy": "per_run"},
            num_agents=10,
        )
    )
    assert not result.skipped
    assert result.valid[2].algorithm.params["consensus_iterations"] == 6


def test_learning_rate_per_algorithm_is_swept_and_replaces_the_shared_one() -> None:
    result = expand_grid(_minimal_grid(algorithm=["local", {"name": "fedavg", "lr": [0.01, 0.03]}]))
    assert [e.algorithm_training.lr for e in result.valid] == [0.001, 0.01, 0.03]
    assert {e.training.lr for e in result.valid} == {0.001}


def test_invalid_learning_rate_is_skipped() -> None:
    result = expand_grid(_minimal_grid(algorithm={"name": "fedavg", "lr": 0}))
    assert len(result.skipped) == 1


def test_passes_become_examples_for_one_run_and_round_trip() -> None:
    budgets = BudgetsConfig.from_dict({**OTHER_BUDGETS, "training_passes": 3})
    assert budgets.resolve(training_pool_size=72).training_examples == 216
    assert BudgetsConfig.from_dict(budgets.to_dict()) == budgets


@pytest.mark.parametrize("training", [{}, {"training_passes": 3, "training_examples": 10}])
def test_exactly_one_training_budget_is_required(training: dict[str, int]) -> None:
    with pytest.raises(ConfigValidationError, match="exactly one"):
        BudgetsConfig.from_dict({**OTHER_BUDGETS, **training})


def test_passes_must_fit_whole_rounds() -> None:
    grid = _minimal_grid(algorithm="local")
    grid["grid"]["budgets"] = {**OTHER_BUDGETS, "training_passes": 3}
    grid["grid"]["training"]["local_epochs"] = 2
    ((_, reason),) = expand_grid(grid).skipped
    assert "multiple of local_epochs" in reason
