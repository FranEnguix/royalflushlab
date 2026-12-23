from __future__ import annotations

from pathlib import Path

from royalflushlab.analysis.analyze_cmd import _applicable_algorithms, _group_members, run_analyze
from royalflushlab.analysis.scan import ExperimentRecord, RunRecord
from tests.unit.analysis._helpers import RING_TOPOLOGY, build_experiment, populate_output_tree

_BUDGETS = {
    "training_examples": 40,
    "algorithm_time_seconds": 3.0,
    "communication_bytes": 100_000,
    "message_count": 50,
}


def test_applicable_algorithms_excludes_non_communicating_members_for_a_communication_budget() -> (
    None
):
    # "local" never communicates, so it must be excluded once the budget in
    # question is communication_bytes/message_count -- otherwise its
    # by-budget trajectory plot would be a misleading flat-zero line.
    record_by_algorithm = {"local": object(), "fedavg": object(), "col": object()}
    applicable = _applicable_algorithms(record_by_algorithm, budget_name="communication_bytes")  # type: ignore[arg-type]
    assert set(applicable) == {"fedavg", "col"}


def test_applicable_algorithms_includes_every_algorithm_for_a_non_communication_budget() -> None:
    record_by_algorithm = {"local": object(), "fedavg": object(), "col": object()}
    applicable = _applicable_algorithms(record_by_algorithm, budget_name="training_examples")  # type: ignore[arg-type]
    assert set(applicable) == {"local", "fedavg", "col"}


def test_group_members_returns_present_subset_of_a_named_group() -> None:
    present = {"fedavg": "a", "col": "b", "local": "c"}
    members = _group_members("col_family", ("fedavg", "col", "acol"), present)  # type: ignore[arg-type]
    assert members == {"fedavg": "a", "col": "b"}  # type: ignore[comparison-overlap]
    # "acol" absent, "local" not in the spec


def test_group_members_global_group_spec_none_returns_every_present_algorithm() -> None:
    present = {"fedavg": "a", "col": "b"}
    result = _group_members("global", None, present)  # type: ignore[arg-type]
    assert result == present  # type: ignore[comparison-overlap]


def _record(experiment_id: str, algorithm: object, **overrides: object) -> ExperimentRecord:
    return ExperimentRecord(
        experiment_id=experiment_id,
        experiment=build_experiment(experiment_id, algorithm=algorithm, **overrides),  # type: ignore[arg-type]
        experiment_dir=Path(f"/fake/{experiment_id}"),
        runs=(RunRecord(seed=1, run_dir=Path(f"/fake/{experiment_id}/run_seed1")),),
    )


def test_run_analyze_produces_by_budget_group_layout_and_cross_distribution_summary(
    tmp_path: Path,
) -> None:
    # One study (fedavg/local/col share every cell dimension but
    # data_distribution), swept over iid and dirichlet(alpha=0.3), so the
    # by-budget group folders and the cross-distribution summary can both be
    # exercised end to end against real artifacts (no mocking of plots.py).
    output_root = tmp_path / "output"
    graphs_dir = tmp_path / "graphs"
    for distribution in ({"name": "iid"}, {"name": "dirichlet", "alpha": 0.3}):
        for algorithm, topology in (
            ("local", None),
            ("fedavg", None),
            (
                {
                    "name": "col",
                    "params": {
                        "consensus_iterations": 1,
                        "consensus_step_warmup_iterations": 1,
                    },
                },
                RING_TOPOLOGY,
            ),
        ):
            algo_name = algorithm if isinstance(algorithm, str) else algorithm["name"]
            experiment = build_experiment(
                f"exp-{algo_name}-{distribution['name']}",
                algorithm=algorithm,
                topology=topology,
                budgets=_BUDGETS,
                data_distribution=distribution,
            )
            populate_output_tree(output_root, graphs_dir, experiment, seeds=[1])

    analysis_output = tmp_path / "analysis"
    run_analyze(
        project="analyzetest",
        output_root=output_root,
        analysis_seed=0,
        analysis_output=analysis_output,
    )

    assert (analysis_output / "analysis_manifest.json").exists()
    by_budget_dir = analysis_output / "by_budget"
    assert {p.name for p in by_budget_dir.iterdir()} == set(_BUDGETS)

    # training_examples applies to every algorithm: global (3), col_family (2:
    # fedavg+col), baselines (2: local+fedavg) all meet their minimum member
    # count; cowl_family/col_vs_cowl have <2 members present and must be
    # skipped entirely (no folder written for them).
    training_examples_dir = by_budget_dir / "training_examples"
    assert (training_examples_dir / "global").is_dir()
    assert (training_examples_dir / "col_family").is_dir()
    assert (training_examples_dir / "baselines").is_dir()
    assert not (training_examples_dir / "cowl_family").exists()
    assert not (training_examples_dir / "col_vs_cowl").exists()
    # These runs recorded no energy, so there is no plot of misleading zeros.
    assert not (training_examples_dir / "co2eq").exists()
    assert (training_examples_dir / "resources").is_dir()

    # communication_bytes excludes "local" entirely, so baselines drops to a
    # single present member (fedavg) and must be skipped for this budget.
    comm_bytes_dir = by_budget_dir / "communication_bytes"
    assert (comm_bytes_dir / "global").is_dir()
    assert (comm_bytes_dir / "col_family").is_dir()
    assert not (comm_bytes_dir / "baselines").exists()

    # Cross-distribution summary: both iid and dirichlet_0.3 contributed to
    # the one shared study, so the learning-curves/robustness/final-results
    # outputs must exist, and the LaTeX table mentions both distributions.
    summary_dir = training_examples_dir / "global" / "summary"
    assert summary_dir.is_dir()
    learning_curve_files = list(summary_dir.glob("*_learning_curves.png"))
    assert learning_curve_files
    final_results_tables = list(summary_dir.glob("*_final_results.tex"))
    assert final_results_tables
    table_text = final_results_tables[0].read_text(encoding="utf-8")
    assert "IID" in table_text
    assert "Dirichlet" in table_text

    # Per-cell, non-comparison diagnostic plots still live at the top level.
    assert list((analysis_output / "plots").glob("*confusion_matrix.png"))
    # The 5 required tables are never "last"-anchored -- they live per
    # (budget, group), not at a top-level "tables/" folder.
    assert not (analysis_output / "tables").exists()
    assert list((training_examples_dir / "global").glob("*predictive_quality.tex"))
    assert list((training_examples_dir / "global").glob("*agent_fairness.tex"))
    assert list((training_examples_dir / "global").glob("*worst_vs_mean_agent.png"))
