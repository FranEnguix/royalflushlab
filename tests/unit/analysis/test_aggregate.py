from __future__ import annotations

from pathlib import Path

import pytest

from royalflushlab.analysis.aggregate import load_budget_run_summary, load_run_summary
from tests.unit.analysis._helpers import build_experiment, populate_output_tree


def test_load_run_summary_for_local_algorithm(tmp_path: Path) -> None:
    output_root = tmp_path / "output"
    experiment = build_experiment("exp-local", algorithm="local")
    experiment_dir = populate_output_tree(output_root, tmp_path / "graphs", experiment, seeds=[1])

    summary = load_run_summary(experiment_dir / "run_seed1", seed=1, algorithm_name="local")
    assert summary.aggregation == "agent_mean"
    assert "f1_macro" in summary.test_metrics
    assert 0.0 <= summary.test_metrics["f1_macro"] <= 1.0
    assert summary.agent_test_f1_macro  # per-agent values present
    assert summary.worst_agent is not None
    assert summary.wall_time_seconds is not None
    assert summary.algorithm_time_seconds is not None
    # local never communicates, so there are zero messages/bytes, not missing values.
    assert summary.final_message_count == 0.0


def test_load_run_summary_for_fedavg_uses_server_model_aggregation(tmp_path: Path) -> None:
    output_root = tmp_path / "output"
    experiment = build_experiment("exp-fedavg", algorithm="fedavg")
    experiment_dir = populate_output_tree(output_root, tmp_path / "graphs", experiment, seeds=[1])

    summary = load_run_summary(experiment_dir / "run_seed1", seed=1, algorithm_name="fedavg")
    assert summary.aggregation == "server_model"
    assert summary.agent_test_f1_macro == {}
    assert summary.final_message_count is not None and summary.final_message_count > 0
    assert summary.model_bytes > 0


def test_load_run_summary_for_centralized_uses_centralized_model_aggregation(
    tmp_path: Path,
) -> None:
    output_root = tmp_path / "output"
    experiment = build_experiment("exp-centralized", algorithm="centralized")
    experiment_dir = populate_output_tree(output_root, tmp_path / "graphs", experiment, seeds=[1])

    summary = load_run_summary(experiment_dir / "run_seed1", seed=1, algorithm_name="centralized")
    assert summary.aggregation == "centralized_model"
    assert summary.final_message_count == 0.0


def test_load_budget_run_summary_reaches_all_four_budgets_for_a_communicating_algorithm(
    tmp_path: Path,
) -> None:
    # The shared TINY_BUDGETS fixture crosses all four budgets almost
    # immediately for a communicating algorithm, so every applicable budget
    # should produce a real, non-None budget-anchored summary.
    output_root = tmp_path / "output"
    experiment = build_experiment("exp-fedavg-reached", algorithm="fedavg")
    experiment_dir = populate_output_tree(output_root, tmp_path / "graphs", experiment, seeds=[1])

    for budget_name in (
        "training_examples",
        "algorithm_time_seconds",
        "communication_bytes",
        "message_count",
    ):
        summary = load_budget_run_summary(
            experiment_dir / "run_seed1", seed=1, algorithm_name="fedavg", budget_name=budget_name
        )
        assert summary is not None, budget_name
        assert "f1_macro" in summary.test_metrics
        assert 0.0 <= summary.test_metrics["f1_macro"] <= 1.0


def test_load_budget_run_summary_local_never_reaches_communication_budgets(tmp_path: Path) -> None:
    # local never communicates, so communication_bytes/message_count are not
    # applicable budgets and must never appear as "reached" -- there is no
    # checkpoint_manifest row for them to report at all.
    output_root = tmp_path / "output"
    experiment = build_experiment("exp-local-reached", algorithm="local")
    experiment_dir = populate_output_tree(output_root, tmp_path / "graphs", experiment, seeds=[1])

    for budget_name in ("training_examples", "algorithm_time_seconds"):
        summary = load_budget_run_summary(
            experiment_dir / "run_seed1", seed=1, algorithm_name="local", budget_name=budget_name
        )
        assert summary is not None, budget_name

    for budget_name in ("communication_bytes", "message_count"):
        summary = load_budget_run_summary(
            experiment_dir / "run_seed1", seed=1, algorithm_name="local", budget_name=budget_name
        )
        assert summary is None, budget_name


def _write_budget_run_fixture(run_dir: Path) -> None:
    """Three evaluation checkpoints (e1 at x=0, e2 at x=50, e3 at x=100),
    with the training_examples budget first reached at e3 -- crafted so the
    interval mean (across all three) is distinguishable from e3's own
    single-checkpoint snapshot value."""
    (run_dir / "checkpoints").mkdir(parents=True)
    (run_dir / "checkpoints" / "checkpoint_manifest.csv").write_text(
        "run_id,model_owner_id,checkpoint_kind,checkpoint_id,filename,checkpoint_target,"
        "checkpoint_actual,global_round,local_round,consensus_iteration,selection_split,"
        "selection_metric_name,selection_metric_value\n"
        "run_seed1,,training_work,e3,,100,100,,,,,,\n",
        encoding="utf-8",
    )
    (run_dir / "common").mkdir(parents=True)
    (run_dir / "common" / "timings.csv").write_text(
        "run_id,record_type,checkpoint_id,evaluation_reason,agent_id,global_round,local_round,"
        "consensus_iteration,started_at_utc,finished_at_utc,algorithm_elapsed_seconds,"
        "wall_time_seconds,duration_seconds,cumulative_message_count,"
        "cumulative_communication_bytes,cumulative_optimizer_steps,cumulative_training_samples\n"
        "run_seed1,evaluation,e1,initial,,,,,t,t,1.0,1.5,0.0,0,0,0,0\n"
        "run_seed1,evaluation,e2,round_end,,,,,t,t,2.0,2.5,0.0,5,500,10,50\n"
        "run_seed1,evaluation,e3,budget,,,,,t,t,3.0,4.0,0.0,10,1000,20,100\n",
        encoding="utf-8",
    )
    (run_dir / "common" / "global_metrics.csv").write_text(
        "run_id,checkpoint_id,evaluated_at_utc,global_round,evaluation_scope,split,aggregation,"
        "metric_name,metric_value,num_samples,source_agent_id\n"
        "run_seed1,e1,t,,,test,agent_mean,f1_macro,0.6,10,\n"
        "run_seed1,e2,t,,,test,agent_mean,f1_macro,0.8,10,\n"
        "run_seed1,e3,t,,,test,agent_mean,f1_macro,1.0,10,\n",
        encoding="utf-8",
    )
    (run_dir / "common" / "agent_metrics.csv").write_text(
        "run_id,checkpoint_id,evaluated_at_utc,agent_id,split,metric_name,metric_value,num_samples\n"
        "run_seed1,e1,t,a1,test,f1_macro,0.5,5\n"
        "run_seed1,e2,t,a1,test,f1_macro,0.7,5\n"
        "run_seed1,e3,t,a1,test,f1_macro,0.9,5\n"
        "run_seed1,e1,t,a2,test,f1_macro,0.6,5\n"
        "run_seed1,e2,t,a2,test,f1_macro,0.8,5\n"
        "run_seed1,e3,t,a2,test,f1_macro,1.0,5\n",
        encoding="utf-8",
    )


def test_load_budget_run_summary_averages_quality_metrics_over_the_interval(
    tmp_path: Path,
) -> None:
    run_dir = tmp_path / "run_seed1"
    _write_budget_run_fixture(run_dir)

    summary = load_budget_run_summary(
        run_dir, seed=1, algorithm_name="local", budget_name="training_examples"
    )
    assert summary is not None
    assert summary.checkpoint_id == "e3"
    # Mean of [0.6, 0.8, 1.0] across the whole interval, not just e3's 1.0.
    assert summary.test_metrics["f1_macro"] == pytest.approx(0.8)
    # a1 mean(0.5,0.7,0.9)=0.7, a2 mean(0.6,0.8,1.0)=0.8 -- worst/best derived
    # from those same interval means, not from a single checkpoint's values.
    assert summary.agent_test_f1_macro["a1"] == pytest.approx(0.7)
    assert summary.agent_test_f1_macro["a2"] == pytest.approx(0.8)
    assert summary.worst_agent == "a1"
    assert summary.best_agent == "a2"


def test_load_budget_run_summary_reports_cumulative_fields_at_the_cutoff_not_averaged(
    tmp_path: Path,
) -> None:
    run_dir = tmp_path / "run_seed1"
    _write_budget_run_fixture(run_dir)

    summary = load_budget_run_summary(
        run_dir, seed=1, algorithm_name="local", budget_name="training_examples"
    )
    assert summary is not None
    # Cumulative counters are the value AT e3 (the cutoff), never averaged
    # across the interval -- that would be meaningless for a monotonic count.
    assert summary.final_message_count == 10.0
    assert summary.final_communication_bytes == 1000.0
    assert summary.algorithm_time_seconds == pytest.approx(3.0)
    assert summary.wall_time_seconds == pytest.approx(4.0)
    assert summary.instrumentation_time_seconds == pytest.approx(1.0)  # 4.0 - 3.0
    assert summary.training_time_seconds is None  # no per-checkpoint snapshot exists


def test_load_budget_run_summary_returns_none_when_budget_never_reached(tmp_path: Path) -> None:
    run_dir = tmp_path / "run_seed1"
    _write_budget_run_fixture(run_dir)

    summary = load_budget_run_summary(
        run_dir, seed=1, algorithm_name="local", budget_name="communication_bytes"
    )
    assert summary is None


def test_load_run_summary_raises_without_last_checkpoint(tmp_path: Path) -> None:
    empty_run_dir = tmp_path / "empty_run"
    (empty_run_dir / "checkpoints").mkdir(parents=True)
    (empty_run_dir / "checkpoints" / "checkpoint_manifest.csv").write_text(
        "run_id,model_owner_id,checkpoint_kind,checkpoint_id,filename,checkpoint_target,"
        "checkpoint_actual,global_round,local_round,consensus_iteration,selection_split,"
        "selection_metric_name,selection_metric_value\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="last"):
        load_run_summary(empty_run_dir, seed=1, algorithm_name="local")
