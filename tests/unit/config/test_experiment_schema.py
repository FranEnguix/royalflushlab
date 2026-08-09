from __future__ import annotations

import copy

import pytest

from royalflushlab.config.errors import ConfigValidationError
from royalflushlab.config.schemas.evaluation_policy import EvaluationPolicy
from royalflushlab.config.schemas.experiment import ConcreteExperiment


def _base_dict() -> dict:
    return {
        "schema_version": 1,
        "experiment_id": "019f5bb6-4a12-70ee-827f-0e9f8d06bf55",
        "project": {"name": "proj", "description": "desc"},
        "runtime": {"device": "auto", "base_seed": 42, "runs": 2},
        "workload": {
            "dataset": {"name": "dry_bean", "train_split": 0.8},
            "model": {"name": "mlp64_32", "dropout": 0.1},
        },
        "data_distribution": {"name": "dirichlet", "alpha": 0.3},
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
            "training_examples": 100,
            "algorithm_time_seconds": 10.0,
            "communication_bytes": 1000,
            "message_count": 100,
        },
        "algorithm": "local",
        "evaluation_policy": EvaluationPolicy.default().to_dict(),
    }


def test_minimal_local_experiment_round_trips() -> None:
    raw = _base_dict()
    experiment = ConcreteExperiment.from_dict(raw)
    assert experiment.algorithm.name == "local"
    assert experiment.topology is None
    round_tripped = ConcreteExperiment.from_dict(experiment.to_dict())
    assert round_tripped == experiment


def test_topology_required_for_col() -> None:
    raw = _base_dict()
    raw["algorithm"] = {
        "name": "col",
        "params": {"consensus_iterations": 5, "consensus_step_warmup_iterations": 2},
    }
    with pytest.raises(ConfigValidationError, match="requires a topology"):
        ConcreteExperiment.from_dict(raw)


def test_topology_forbidden_for_local() -> None:
    raw = _base_dict()
    raw["topology"] = {"source": "generated", "seed_policy": "fixed", "name": "ring"}
    with pytest.raises(ConfigValidationError, match="does not use a topology"):
        ConcreteExperiment.from_dict(raw)


def test_col_with_topology_round_trips() -> None:
    raw = _base_dict()
    raw["algorithm"] = {
        "name": "col",
        "params": {"consensus_iterations": 5, "consensus_step_warmup_iterations": 2},
    }
    raw["topology"] = {"source": "generated", "seed_policy": "fixed", "name": "ring"}
    experiment = ConcreteExperiment.from_dict(raw)
    assert experiment.topology is not None
    assert experiment.topology.name == "ring"
    round_tripped = ConcreteExperiment.from_dict(experiment.to_dict())
    assert round_tripped == experiment


def test_strict_topology_rejects_degenerate_small_world_by_default() -> None:
    raw = _base_dict()
    raw["algorithm"] = {
        "name": "col",
        "params": {"consensus_iterations": 5, "consensus_step_warmup_iterations": 2},
    }
    # num_agents=5 (from _base_dict), k=4: a complete graph, not really small_world.
    raw["topology"] = {
        "source": "generated",
        "seed_policy": "fixed",
        "name": "small_world",
        "k": 4,
        "p": 0.2,
        "seed": 1,
    }
    with pytest.raises(ConfigValidationError, match="complete graph"):
        ConcreteExperiment.from_dict(raw)


def test_strict_topology_false_allows_loading_historical_degenerate_config() -> None:
    # rfl analyze's retrospective reload must not crash on data that was
    # generated before the strict check existed.
    raw = _base_dict()
    raw["algorithm"] = {
        "name": "col",
        "params": {"consensus_iterations": 5, "consensus_step_warmup_iterations": 2},
    }
    raw["topology"] = {
        "source": "generated",
        "seed_policy": "fixed",
        "name": "small_world",
        "k": 4,
        "p": 0.2,
        "seed": 1,
    }
    experiment = ConcreteExperiment.from_dict(raw, strict_topology=False)
    assert experiment.topology is not None
    assert experiment.topology.k == 4


def test_unknown_top_level_field_rejected() -> None:
    raw = _base_dict()
    raw["not_a_field"] = 1
    with pytest.raises(ConfigValidationError, match="unknown field"):
        ConcreteExperiment.from_dict(raw)


def test_missing_required_field_rejected() -> None:
    raw = _base_dict()
    del raw["training"]
    with pytest.raises(ConfigValidationError, match="missing required field"):
        ConcreteExperiment.from_dict(raw)


def test_incompatible_dataset_model_rejected() -> None:
    raw = _base_dict()
    raw["workload"] = {
        "dataset": {"name": "dry_bean", "train_split": 0.8},
        "model": {"name": "mobilenet_v3_small"},
    }
    with pytest.raises(ConfigValidationError, match="Invalid dataset/model combination"):
        ConcreteExperiment.from_dict(raw)


def test_infeasible_num_agents_rejected() -> None:
    raw = _base_dict()
    raw["num_agents"] = 100000
    with pytest.raises(ConfigValidationError, match="trainable samples"):
        ConcreteExperiment.from_dict(raw)


def test_nonpositive_budget_rejected() -> None:
    raw = _base_dict()
    raw["budgets"]["training_examples"] = 0
    with pytest.raises(ConfigValidationError):
        ConcreteExperiment.from_dict(raw)


def test_filename_matches_documented_convention_no_topology() -> None:
    raw = _base_dict()
    raw["project"]["name"] = "thesis_baselines"
    raw["num_agents"] = 10
    raw["algorithm"] = "fedavg"
    experiment = ConcreteExperiment.from_dict(raw)
    assert experiment.filename() == (
        "thesis_baselines__n010__fedavg__019f5bb6-4a12-70ee-827f-0e9f8d06bf55.yml"
    )


def test_filename_matches_documented_convention_with_topology() -> None:
    raw = _base_dict()
    raw["project"]["name"] = "thesis_baselines"
    raw["num_agents"] = 5
    raw["algorithm"] = {
        "name": "acol",
        "params": {"consensus_iterations": 5, "consensus_step_warmup_iterations": 2},
    }
    raw["topology"] = {"source": "generated", "seed_policy": "fixed", "name": "ring"}
    experiment = ConcreteExperiment.from_dict(raw)
    assert experiment.filename() == (
        "thesis_baselines__n005__acol__ring__019f5bb6-4a12-70ee-827f-0e9f8d06bf55.yml"
    )


def test_deep_copy_independence() -> None:
    raw = _base_dict()
    experiment = ConcreteExperiment.from_dict(raw)
    raw_copy = copy.deepcopy(raw)
    raw_copy["num_agents"] = 999
    # Mutating a copy of the original raw dict must not affect the parsed object.
    assert experiment.num_agents == 5
