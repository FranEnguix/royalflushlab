from __future__ import annotations

import uuid

import pytest

from royalflushlab.config.errors import ConfigValidationError
from royalflushlab.config.grid import expand_grid, expand_mapping, expand_value
from royalflushlab.config.schemas.evaluation_policy import EvaluationPolicy
from royalflushlab.randomness import topology_per_run_seed


def test_expand_value_scalar_is_single_alternative() -> None:
    assert expand_value(5) == [5]


def test_expand_value_list_is_alternatives() -> None:
    assert expand_value([1, 2, 3]) == [1, 2, 3]


def test_expand_mapping_cartesian_product() -> None:
    result = expand_mapping({"a": [1, 2], "b": [10, 20]})
    assert result == [
        {"a": 1, "b": 10},
        {"a": 1, "b": 20},
        {"a": 2, "b": 10},
        {"a": 2, "b": 20},
    ]


def test_expand_value_nested_list_of_mappings_with_inner_sweep() -> None:
    # One workload alternative whose model.dropout is itself swept.
    value = [{"dataset": {"name": "dry_bean"}, "model": {"dropout": [0.1, 0.2]}}]
    result = expand_value(value)
    assert result == [
        {"dataset": {"name": "dry_bean"}, "model": {"dropout": 0.1}},
        {"dataset": {"name": "dry_bean"}, "model": {"dropout": 0.2}},
    ]


def _minimal_grid(
    *, algorithm: object, topology: dict | None = None, num_agents: object = 5
) -> dict:
    grid: dict = {
        "schema_version": 1,
        "project": {"name": "proj", "description": "d"},
        "runtime": {"device": "cpu", "base_seed": 1, "runs": 1},
        "grid": {
            "workload": [
                {
                    "dataset": {"name": "dry_bean", "train_split": 0.8},
                    "model": {"name": "mlp64_32"},
                }
            ],
            "data_distribution": {"name": "iid"},
            "num_agents": num_agents,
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
            "algorithm": algorithm,
        },
    }
    if topology is not None:
        grid["grid"]["topology"] = topology
    return grid


def test_topology_free_algorithm_expands_once_regardless_of_topology_sweep() -> None:
    grid = _minimal_grid(
        algorithm=["local", "centralized"],
        topology={
            "source": "generated",
            "seed_policy": "fixed",
            "name": "small_world",
            "k": [2, 4],
            "p": 0.2,
            "seed": 42,
        },
    )
    result = expand_grid(grid)
    assert not result.skipped
    # 2 algorithms x 1 (topology collapsed) = 2, not 2 x 2 topology alternatives.
    assert len(result.valid) == 2
    assert all(e.topology is None for e in result.valid)


def test_topology_dependent_algorithm_is_crossed_with_topology() -> None:
    grid = _minimal_grid(
        algorithm={
            "name": "col",
            "params": {"consensus_iterations": 5, "consensus_step_warmup_iterations": 2},
        },
        topology={
            "source": "generated",
            "seed_policy": "fixed",
            "name": "small_world",
            "k": [2, 4],
            "p": 0.2,
            "seed": 42,
        },
        num_agents=10,
    )
    result = expand_grid(grid)
    assert not result.skipped
    assert len(result.valid) == 2
    assert {e.topology.k for e in result.valid if e.topology} == {2, 4}


def test_topology_dependent_algorithm_without_topology_block_is_skipped() -> None:
    grid = _minimal_grid(
        algorithm={
            "name": "col",
            "params": {"consensus_iterations": 5, "consensus_step_warmup_iterations": 2},
        }
    )
    result = expand_grid(grid)
    assert result.valid == []
    assert len(result.skipped) == 1
    assert "requires a topology" in result.skipped[0][1]


def test_every_experiment_gets_a_unique_uuid7_experiment_id() -> None:
    grid = _minimal_grid(algorithm=["local", "centralized", "fedavg"])
    result = expand_grid(grid)
    ids = [e.experiment_id for e in result.valid]
    assert len(ids) == len(set(ids)) == 3
    for eid in ids:
        parsed = uuid.UUID(eid)
        assert parsed.version == 7


def test_expansion_order_is_stable_across_runs() -> None:
    grid = _minimal_grid(algorithm=["local", "centralized", "fedavg"])
    names_1 = [e.algorithm.name for e in expand_grid(grid).valid]
    names_2 = [e.algorithm.name for e in expand_grid(grid).valid]
    assert names_1 == names_2 == ["local", "centralized", "fedavg"]


def test_invalid_algorithm_name_is_skipped_not_raised() -> None:
    grid = _minimal_grid(algorithm=["local", "not_a_real_algorithm"])
    result = expand_grid(grid)
    assert len(result.valid) == 1
    assert result.valid[0].algorithm.name == "local"
    assert len(result.skipped) == 1


def test_incompatible_workload_across_sweep_is_skipped() -> None:
    grid = _minimal_grid(algorithm=["local"])
    grid["grid"]["workload"] = [
        {"dataset": {"name": "dry_bean", "train_split": 0.8}, "model": {"name": "mlp64_32"}},
        {
            "dataset": {"name": "dry_bean", "train_split": 0.8},
            "model": {"name": "mobilenet_v3_small"},
        },
    ]
    result = expand_grid(grid)
    assert len(result.valid) == 1
    assert len(result.skipped) == 1
    assert "Invalid dataset/model combination" in result.skipped[0][1]


def test_grid_schema_version_mismatch_raises() -> None:
    grid = _minimal_grid(algorithm="local")
    grid["schema_version"] = 999
    with pytest.raises(ConfigValidationError):
        expand_grid(grid)


def test_evaluation_policy_materialized_into_every_experiment() -> None:
    grid = _minimal_grid(algorithm="local")
    result = expand_grid(grid)
    assert result.valid[0].evaluation_policy == EvaluationPolicy.default()


def _ring_topology() -> dict:
    return {"source": "generated", "seed_policy": "fixed", "name": "ring", "seed": 1}


def test_num_agents_multiply_expression_resolved_per_swept_value() -> None:
    grid = _minimal_grid(
        algorithm={
            "name": "col",
            "params": {
                "consensus_iterations": "num_agents * 2",
                "consensus_step_warmup_iterations": 1,
            },
        },
        topology=_ring_topology(),
        num_agents=[4, 6],
    )
    result = expand_grid(grid)
    assert result.skipped == []
    by_num_agents = {e.num_agents: e for e in result.valid}
    assert by_num_agents[4].algorithm.params["consensus_iterations"] == 8
    assert by_num_agents[6].algorithm.params["consensus_iterations"] == 12


def test_num_agents_nested_expression_in_topology_k() -> None:
    # small_world requires an even k; num_agents // 2 alone is odd unless
    # num_agents is a multiple of 4, so the template rounds down to the
    # nearest even value via a nested expression instead.
    grid = _minimal_grid(
        algorithm={
            "name": "col",
            "params": {"consensus_iterations": 10, "consensus_step_warmup_iterations": 1},
        },
        topology={
            "source": "generated",
            "seed_policy": "fixed",
            "name": "small_world",
            "k": "2 * (num_agents // 4)",
            "p": 0.2,
            "seed": 1,
        },
        num_agents=[6, 10],
    )
    result = expand_grid(grid)
    assert result.skipped == []
    by_num_agents = {e.num_agents: e for e in result.valid}
    topology_6 = by_num_agents[6].topology
    topology_10 = by_num_agents[10].topology
    assert topology_6 is not None and topology_10 is not None
    assert topology_6.k == 2
    assert topology_10.k == 4


def test_invalid_num_agents_expression_is_skipped_not_raised() -> None:
    grid = _minimal_grid(
        algorithm={
            "name": "col",
            "params": {
                "consensus_iterations": "num_agents * unknown_name",
                "consensus_step_warmup_iterations": 1,
            },
        },
        topology=_ring_topology(),
    )
    result = expand_grid(grid)
    assert result.valid == []
    assert len(result.skipped) == 1
    assert "Invalid grid expression" in result.skipped[0][1]


def test_num_agents_expression_supports_add_and_subtract() -> None:
    grid = _minimal_grid(
        algorithm={
            "name": "col",
            "params": {
                "consensus_iterations": "num_agents + 1",
                "consensus_step_warmup_iterations": "num_agents - 1",
            },
        },
        topology=_ring_topology(),
        num_agents=5,
    )
    result = expand_grid(grid)
    assert result.skipped == []
    params = result.valid[0].algorithm.params
    assert params["consensus_iterations"] == 6
    assert params["consensus_step_warmup_iterations"] == 4


def test_plain_numeric_values_are_unaffected_by_num_agents_expression_resolution() -> None:
    grid = _minimal_grid(
        algorithm={
            "name": "col",
            "params": {"consensus_iterations": 42, "consensus_step_warmup_iterations": 1},
        },
        topology=_ring_topology(),
        num_agents=5,
    )
    result = expand_grid(grid)
    assert result.skipped == []
    assert result.valid[0].algorithm.params["consensus_iterations"] == 42


def test_unrelated_string_params_are_not_mistaken_for_num_agents_expressions() -> None:
    # similarity_function is a real string-valued param; it must pass
    # through untouched rather than being matched against the expression
    # pattern (or raising) just because it happens to be a string.
    grid = _minimal_grid(
        algorithm={
            "name": "sim_sacoal_kappa",
            "params": {
                "consensus_iterations": "num_agents * 2",
                "consensus_step_warmup_iterations": "num_agents * 5",
                "bootstrap_epochs": 1,
                "similarity_function": "cosine",
                "intra_coalition_probability": 0.8,
                "kappa": 0.3,
            },
        },
        topology=_ring_topology(),
        num_agents=5,
    )
    result = expand_grid(grid)
    assert result.skipped == []
    params = result.valid[0].algorithm.params
    assert params["similarity_function"] == "cosine"
    assert params["consensus_iterations"] == 10
    assert params["consensus_step_warmup_iterations"] == 25


def test_graph_diameter_resolves_for_a_ring_topology() -> None:
    # An n-cycle's diameter is floor(n/2); for n=5 that's 2.
    grid = _minimal_grid(
        algorithm={
            "name": "col",
            "params": {
                "consensus_iterations": 10,
                "consensus_step_warmup_iterations": "graph_diameter",
            },
        },
        topology=_ring_topology(),
        num_agents=5,
    )
    result = expand_grid(grid)
    assert result.skipped == []
    assert result.valid[0].algorithm.params["consensus_step_warmup_iterations"] == 2


def test_graph_diameter_resolves_for_a_complete_topology() -> None:
    # Every pair of nodes is directly connected -> diameter 1, regardless
    # of num_agents.
    grid = _minimal_grid(
        algorithm={
            "name": "col",
            "params": {
                "consensus_iterations": 10,
                "consensus_step_warmup_iterations": "graph_diameter * 3",
            },
        },
        topology={"source": "generated", "seed_policy": "fixed", "name": "complete"},
        num_agents=6,
    )
    result = expand_grid(grid)
    assert result.skipped == []
    assert result.valid[0].algorithm.params["consensus_step_warmup_iterations"] == 3


def test_graph_diameter_matches_an_independently_built_small_world_graph() -> None:
    expected_diameter = _diameter_of_small_world(num_agents=10, k=4, p=0.2, seed=7)
    grid = _minimal_grid(
        algorithm={
            "name": "col",
            "params": {
                "consensus_iterations": 10,
                "consensus_step_warmup_iterations": "graph_diameter",
            },
        },
        topology={
            "source": "generated",
            "seed_policy": "fixed",
            "name": "small_world",
            "k": 4,
            "p": 0.2,
            "seed": 7,
        },
        num_agents=10,
    )
    result = expand_grid(grid)
    assert result.skipped == []
    assert result.valid[0].algorithm.params["consensus_step_warmup_iterations"] == expected_diameter


def _diameter_of_small_world(*, num_agents: int, k: int, p: float, seed: int) -> int:
    import networkx as nx

    from royalflushlab.topology.build import build_small_world

    return int(nx.diameter(build_small_world(num_agents, k=k, p=p, seed=seed)))


def test_graph_diameter_with_per_run_seeds_is_the_largest_over_the_runs() -> None:
    grid = _minimal_grid(
        algorithm={
            "name": "col",
            "params": {
                "consensus_iterations": 10,
                "consensus_step_warmup_iterations": "graph_diameter",
            },
        },
        topology={
            "source": "generated",
            "seed_policy": "per_run",
            "name": "small_world",
            "k": 4,
            "p": 0.2,
            "seed": 7,
        },
        num_agents=10,
    )
    result = expand_grid(grid)
    (experiment,) = result.valid
    diameters = [
        _diameter_of_small_world(num_agents=10, k=4, p=0.2, seed=topology_per_run_seed(run_seed, 7))
        for run_seed in experiment.runtime.seeds()
    ]
    assert experiment.algorithm.params["consensus_step_warmup_iterations"] == max(diameters)


def test_graph_diameter_referenced_by_a_topology_free_algorithm_is_skipped_not_raised() -> None:
    # fedprox never requires a topology, so graph_diameter is never bound
    # for it -- a clear skip, not a silent passthrough that would surface
    # as a confusing "mu must be a positive number" error instead.
    grid = _minimal_grid(algorithm={"name": "fedprox", "params": {"mu": "graph_diameter"}})
    result = expand_grid(grid)
    assert result.valid == []
    assert len(result.skipped) == 1
    assert "not available in this context" in result.skipped[0][1]
