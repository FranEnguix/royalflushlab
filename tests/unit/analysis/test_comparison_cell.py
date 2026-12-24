from __future__ import annotations

from pathlib import Path

import pytest

from royalflushlab.analysis.comparison_cell import (
    ComparisonCellError,
    cell_key,
    cell_label,
    distribution_display_name,
    group_by_cell,
    group_by_study,
    heterogeneity_sort_key,
    study_key,
    study_label,
    topology_label,
)
from royalflushlab.analysis.scan import ExperimentRecord
from royalflushlab.config.schemas.evaluation_policy import EvaluationPolicy
from royalflushlab.config.schemas.experiment import ConcreteExperiment
from royalflushlab.config.schemas.topology import TopologyConfig

BASE = {
    "schema_version": 1,
    "project": {"name": "p", "description": "d"},
    "runtime": {"device": "cpu", "base_seed": 1, "runs": 1},
    "workload": {"dataset": {"name": "dry_bean", "train_split": 0.8}, "model": {"name": "mlp4"}},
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
    "budgets": {
        "training_examples": 10,
        "algorithm_time_seconds": 1.0,
        "communication_bytes": 100,
        "message_count": 10,
    },
    "evaluation_policy": EvaluationPolicy.default().to_dict(),
}


def _record(experiment_id: str, algorithm: object, **overrides: object) -> ExperimentRecord:
    raw = dict(BASE)
    raw.update(overrides)
    raw["experiment_id"] = experiment_id
    raw["algorithm"] = algorithm
    experiment = ConcreteExperiment.from_dict(raw)
    return ExperimentRecord(
        experiment_id=experiment_id,
        experiment=experiment,
        experiment_dir=Path(f"/fake/{experiment_id}"),
        runs=(),
    )


def test_same_cell_except_algorithm_groups_together() -> None:
    record_a = _record("exp-a", "local")
    record_b = _record("exp-b", "fedavg")
    groups = group_by_cell([record_a, record_b])
    assert len(groups) == 1
    assert len(next(iter(groups.values()))) == 2


def test_different_num_agents_are_separate_cells() -> None:
    record_a = _record("exp-a", "local", num_agents=3)
    record_b = _record("exp-b", "local", num_agents=5)
    groups = group_by_cell([record_a, record_b])
    assert len(groups) == 2


def test_different_budgets_are_separate_cells() -> None:
    record_a = _record("exp-a", "local")
    record_b = _record(
        "exp-b",
        "local",
        budgets={
            "training_examples": 999,
            "algorithm_time_seconds": 1.0,
            "communication_bytes": 100,
            "message_count": 10,
        },
    )
    groups = group_by_cell([record_a, record_b])
    assert len(groups) == 2


def test_cell_key_ignores_algorithm_params() -> None:
    record_a = _record("exp-a", {"name": "fedprox", "params": {"mu": 0.1}})
    record_b = _record("exp-b", {"name": "fedprox", "params": {"mu": 0.5}})
    assert cell_key(record_a) == cell_key(record_b)


def test_cell_label_is_stable_and_readable() -> None:
    record = _record("exp-a", "local")
    label = cell_label([record])
    assert "dry_bean" in label
    assert "mlp4" in label
    assert "n003" in label


def test_cell_label_distinguishes_different_dirichlet_alphas() -> None:
    # Regression: cell_key() already separates different alpha values into
    # different cells, but cell_label() must too, or analyze_cmd.py writes
    # every such cell's tables/plots to the same filename, silently
    # overwriting all but the last-processed alpha's results.
    record_a = _record("exp-a", "local", data_distribution={"name": "dirichlet", "alpha": 0.1})
    record_b = _record("exp-b", "local", data_distribution={"name": "dirichlet", "alpha": 0.3})
    assert cell_key(record_a) != cell_key(record_b)
    label_a = cell_label([record_a])
    label_b = cell_label([record_b])
    assert label_a != label_b
    assert "0.1" in label_a
    assert "0.3" in label_b
    # Underscore, not hyphen, separates the distribution name from alpha
    # (segments themselves stay separated by the "__" convention).
    assert "dirichlet_0.1" in label_a
    assert "dirichlet_0.3" in label_b


def test_topology_free_and_topology_using_algorithms_share_a_cell() -> None:
    # design doc's "Inter-family comparison" explicitly compares local/
    # centralized/fedavg/fedprox (no topology) against col/acol/sacoal_*
    # (topology) in one study.
    record_local = _record("exp-local", "local")
    record_col = _record(
        "exp-col",
        {
            "name": "col",
            "params": {"consensus_iterations": 5, "consensus_step_warmup_iterations": 2},
        },
        topology={"source": "generated", "seed_policy": "fixed", "name": "ring"},
    )
    groups = group_by_cell([record_local, record_col])
    assert len(groups) == 1
    assert len(next(iter(groups.values()))) == 2


COL = {"name": "col", "params": {"consensus_iterations": 5, "consensus_step_warmup_iterations": 2}}
RING = {"source": "generated", "seed_policy": "fixed", "name": "ring"}
COMPLETE = {"source": "generated", "seed_policy": "fixed", "name": "complete"}


def test_each_topology_gets_its_own_cell_with_every_topology_free_algorithm() -> None:
    records = [
        _record("exp-fedavg", "fedavg"),
        _record("exp-ring", COL, topology=RING),
        _record("exp-complete", COL, topology=COMPLETE),
    ]
    cells = {
        cell_label(cell): {r.experiment_id for r in cell}
        for cell in group_by_cell(records).values()
    }
    assert cells == {
        "dry_bean__mlp4__iid__n003__complete": {"exp-fedavg", "exp-complete"},
        "dry_bean__mlp4__iid__n003__ring": {"exp-fedavg", "exp-ring"},
    }
    studies = group_by_study(records)
    assert len(studies) == 2
    assert all(len(cells) == 1 for cells in studies.values())


def test_topologies_that_differ_in_any_setting_have_different_labels() -> None:
    base = {"source": "generated", "name": "small_world", "seed_policy": "fixed"}
    variants = [
        {**base, "k": 2, "p": 0.2, "seed": 1},
        {**base, "k": 4, "p": 0.2, "seed": 1},
        {**base, "k": 2, "p": 0.3, "seed": 1},
        {**base, "k": 2, "p": 0.2, "seed": 2},
        {**base, "k": 2, "p": 0.2, "seed": 1, "seed_policy": "per_run"},
    ]
    assert len({topology_label(TopologyConfig.from_dict(v)) for v in variants}) == len(variants)


def test_custom_topologies_with_the_same_filename_are_rejected(tmp_path: Path) -> None:
    records = []
    for folder in ("a", "b"):
        path = tmp_path / folder / "net.gml"
        path.parent.mkdir()
        path.touch()
        topology = {"source": "custom", "seed_policy": "fixed", "path": str(path)}
        records.append(_record(f"exp-{folder}", COL, topology=topology))
    with pytest.raises(ComparisonCellError, match="both named"):
        group_by_cell(records)


def test_study_key_ignores_distribution_but_not_other_fields() -> None:
    record_iid = _record("exp-iid", "local", data_distribution={"name": "iid"})
    record_dirichlet = _record(
        "exp-dirichlet", "local", data_distribution={"name": "dirichlet", "alpha": 0.3}
    )
    assert study_key(record_iid) == study_key(record_dirichlet)
    # ... but still distinguishes every other cell dimension.
    record_more_agents = _record("exp-more", "local", num_agents=10)
    assert study_key(record_iid) != study_key(record_more_agents)


def test_group_by_study_groups_cells_sharing_everything_but_distribution() -> None:
    record_iid = _record("exp-iid", "local", data_distribution={"name": "iid"})
    record_dirichlet = _record(
        "exp-dirichlet", "local", data_distribution={"name": "dirichlet", "alpha": 0.3}
    )
    studies = group_by_study([record_iid, record_dirichlet])
    assert len(studies) == 1
    cells = next(iter(studies.values()))
    assert len(cells) == 2  # two distinct cells (iid, dirichlet_0.3) within the one study


def test_study_label_omits_distribution() -> None:
    record = _record("exp-a", "local")
    label = study_label([record])
    assert "dry_bean" in label
    assert "mlp4" in label
    assert "n003" in label
    assert "iid" not in label


def test_heterogeneity_sort_key_orders_iid_first_then_descending_alpha() -> None:
    labels = ["dirichlet_0.1", "iid", "dirichlet_0.5", "dirichlet_0.3"]
    assert sorted(labels, key=heterogeneity_sort_key) == [
        "iid",
        "dirichlet_0.5",
        "dirichlet_0.3",
        "dirichlet_0.1",
    ]


def test_distribution_display_name() -> None:
    assert distribution_display_name("iid") == "IID"
    assert distribution_display_name("dirichlet_0.1") == "Dirichlet (α=0.1)"  # noqa: RUF001


def test_initial_weights_separate_cells_and_only_exceptions_are_named() -> None:
    shared = _record("exp-a", "local")
    training = {**shared.experiment.training.to_dict(), "initial_weights": "per_agent"}
    per_agent = _record("exp-b", "local", training=training)
    assert len(group_by_cell([shared, per_agent])) == 2
    assert "init" not in cell_label([shared])
    assert cell_label([per_agent]).endswith("__per_agent_init")
    assert study_label([per_agent]).endswith("__per_agent_init")
