from __future__ import annotations

from pathlib import Path

import pytest

from royalflushlab.analysis.trajectories import (
    async_trajectory,
    budget_reached_x_values,
    global_round_trajectory,
    round_duration_trajectory,
)
from tests.unit.analysis._helpers import RING_TOPOLOGY, build_experiment, populate_output_tree


def test_global_round_trajectory_exact_alignment(tmp_path: Path) -> None:
    # algorithm_time_seconds is a real wall-clock budget (design doc: "hardware-
    # dependent and not deterministically replayable"), so different seeds/runs
    # can take a different number of rounds to cross it; a trajectory point's
    # contributing-run count can therefore be less than the seed count at later
    # rounds, but never more, and round 1 is always reached by every seed.
    output_root = tmp_path / "output"
    experiment = build_experiment("exp-local-traj", algorithm="local")
    experiment_dir = populate_output_tree(
        output_root, tmp_path / "graphs", experiment, seeds=[1, 2]
    )

    run_dirs = [experiment_dir / "run_seed1", experiment_dir / "run_seed2"]
    points = global_round_trajectory(run_dirs, metric_name="f1_macro", aggregation="agent_mean")

    assert points  # at least round 1 produced a point
    for point in points:
        assert 1 <= point.n <= 2
        assert isinstance(point.mean, float)
    assert points[0].n == 2  # every seed reaches the first round
    for point in points:
        assert isinstance(point.median, float)


def test_global_round_trajectory_reports_contributing_run_count(tmp_path: Path) -> None:
    output_root = tmp_path / "output"
    experiment = build_experiment("exp-local-traj2", algorithm="local")
    experiment_dir = populate_output_tree(
        output_root, tmp_path / "graphs", experiment, seeds=[1, 2, 3]
    )

    run_dirs = [experiment_dir / f"run_seed{s}" for s in (1, 2, 3)]
    points = global_round_trajectory(run_dirs, metric_name="f1_macro", aggregation="agent_mean")
    assert points
    assert all(1 <= point.n <= 3 for point in points)
    assert points[0].n == 3  # every seed reaches the first round


def test_async_trajectory_uses_latest_observation_at_or_before_grid_point(tmp_path: Path) -> None:
    output_root = tmp_path / "output"
    experiment = build_experiment(
        "exp-acol-traj",
        algorithm={
            "name": "acol",
            "params": {"consensus_iterations": 1, "consensus_step_warmup_iterations": 1},
        },
        topology=RING_TOPOLOGY,
    )
    experiment_dir = populate_output_tree(
        output_root, tmp_path / "graphs", experiment, seeds=[1, 2]
    )

    run_dirs = [experiment_dir / "run_seed1", experiment_dir / "run_seed2"]
    points = async_trajectory(
        run_dirs,
        metric_name="f1_macro",
        aggregation="agent_mean",
        x_field="algorithm_elapsed_seconds",
        grid_size=5,
    )
    assert points
    for point in points:
        assert point.n >= 1
        assert point.n <= 2


def test_global_round_trajectory_median_matches_hand_calculation(tmp_path: Path) -> None:
    header = (
        "run_id,checkpoint_id,evaluated_at_utc,global_round,evaluation_scope,split,"
        "aggregation,metric_name,metric_value,num_samples,source_agent_id\n"
    )
    rows = {
        1: "run_seed1,e1,2026-01-01T00:00:00Z,1,global,test,agent_mean,f1_macro,0.10,10,\n",
        2: "run_seed2,e1,2026-01-01T00:00:00Z,1,global,test,agent_mean,f1_macro,0.20,10,\n",
        3: "run_seed3,e1,2026-01-01T00:00:00Z,1,global,test,agent_mean,f1_macro,0.90,10,\n",
    }
    run_dirs = []
    for seed, row in rows.items():
        run_dir = tmp_path / f"run_seed{seed}" / "common"
        run_dir.mkdir(parents=True)
        (run_dir / "global_metrics.csv").write_text(header + row, encoding="utf-8")
        run_dirs.append(tmp_path / f"run_seed{seed}")

    points = global_round_trajectory(run_dirs, metric_name="f1_macro", aggregation="agent_mean")
    assert len(points) == 1
    # values [0.10, 0.20, 0.90]: mean=0.40, median=0.20 (the middle value, not the mean)
    assert points[0].mean == pytest.approx(0.40)
    assert points[0].median == pytest.approx(0.20)


def test_trajectory_empty_when_no_runs() -> None:
    assert (
        async_trajectory(
            [], metric_name="f1_macro", aggregation="agent_mean", x_field="wall_time_seconds"
        )
        == []
    )
    assert global_round_trajectory([], metric_name="f1_macro", aggregation="agent_mean") == []


def _write_async_run(run_dir: Path, evals: list[tuple[float, float]]) -> None:
    gm_header = (
        "run_id,checkpoint_id,evaluated_at_utc,global_round,evaluation_scope,split,"
        "aggregation,metric_name,metric_value,num_samples,source_agent_id\n"
    )
    t_header = (
        "run_id,record_type,checkpoint_id,evaluation_reason,agent_id,global_round,local_round,"
        "consensus_iteration,started_at_utc,finished_at_utc,algorithm_elapsed_seconds,"
        "wall_time_seconds,duration_seconds,cumulative_message_count,"
        "cumulative_communication_bytes,cumulative_optimizer_steps,cumulative_training_samples\n"
    )
    gm_rows, t_rows = [], []
    for i, (x, value) in enumerate(evals):
        checkpoint_id = f"e{i}"
        gm_rows.append(
            f"run1,{checkpoint_id},2026-01-01T00:00:00Z,,local,test,agent_mean,f1_macro,"
            f"{value},10,\n"
        )
        t_rows.append(
            f"run1,evaluation,{checkpoint_id},round_end,,,,,2026-01-01T00:00:00Z,"
            f"2026-01-01T00:00:00Z,{x},{x},0.0,,,,\n"
        )
    common = run_dir / "common"
    common.mkdir(parents=True)
    (common / "global_metrics.csv").write_text(gm_header + "".join(gm_rows), encoding="utf-8")
    (common / "timings.csv").write_text(t_header + "".join(t_rows), encoding="utf-8")


def test_async_trajectory_does_not_forward_fill_past_a_runs_own_range(tmp_path: Path) -> None:
    # A shorter run (ends at x=10) must drop out of grid points beyond its own
    # observed range rather than contributing its stale final value forever;
    # the design doc states "later points can have fewer contributing runs".
    short_run = tmp_path / "run_short"
    long_run = tmp_path / "run_long"
    _write_async_run(short_run, [(0.0, 0.1), (10.0, 0.5)])
    _write_async_run(long_run, [(0.0, 0.1), (10.0, 0.5), (20.0, 0.7), (30.0, 0.9)])

    points = async_trajectory(
        [short_run, long_run],
        metric_name="f1_macro",
        aggregation="agent_mean",
        x_field="algorithm_elapsed_seconds",
        grid_size=7,
    )
    by_x = {round(p.x): p for p in points}
    assert by_x[10].n == 2  # both runs have observed up to x=10
    # Beyond the short run's own termination (x=10), only the long run
    # qualifies -- the short run's last value (0.5) must not be blended in.
    assert by_x[20].n == 1
    assert by_x[20].mean == pytest.approx(0.7)
    assert by_x[30].n == 1
    assert by_x[30].mean == pytest.approx(0.9)


def test_async_trajectory_tie_breaks_deterministically_on_the_later_observation(
    tmp_path: Path,
) -> None:
    # Two evaluations can legitimately tie on x_field (e.g. no bytes/messages
    # sent between them); "latest observation at or before" must resolve to
    # the temporally later one (0.9), never an arbitrary one.
    run_dir = tmp_path / "run1"
    _write_async_run(run_dir, [(0.0, 0.1), (10.0, 0.5), (10.0, 0.9)])

    points = async_trajectory(
        [run_dir],
        metric_name="f1_macro",
        aggregation="agent_mean",
        x_field="algorithm_elapsed_seconds",
        grid_size=2,
    )
    assert points[-1].x == pytest.approx(10.0)
    assert points[-1].mean == pytest.approx(0.9)


_TIMINGS_HEADER = (
    "run_id,record_type,checkpoint_id,evaluation_reason,agent_id,global_round,local_round,"
    "consensus_iteration,started_at_utc,finished_at_utc,algorithm_elapsed_seconds,"
    "wall_time_seconds,duration_seconds,cumulative_message_count,"
    "cumulative_communication_bytes,cumulative_optimizer_steps,cumulative_training_samples\n"
)


def _write_round_timings(run_dir: Path, rows: list[dict[str, object]]) -> None:
    common = run_dir / "common"
    common.mkdir(parents=True, exist_ok=True)
    lines = [_TIMINGS_HEADER]
    for row in rows:
        agent_id = row.get("agent_id", "")
        global_round = row.get("global_round", "")
        local_round = row.get("local_round", "")
        lines.append(
            f"run1,{row['record_type']},,,{agent_id},{global_round},{local_round},,"
            f"2026-01-01T00:00:00Z,2026-01-01T00:00:00Z,{row['algorithm_elapsed_seconds']},"
            f"{row['algorithm_elapsed_seconds']},0.0,,,,\n"
        )
    (common / "timings.csv").write_text("".join(lines), encoding="utf-8")


def test_round_duration_trajectory_global_round_is_the_delta_between_completions(
    tmp_path: Path,
) -> None:
    run_dir = tmp_path / "run1"
    _write_round_timings(
        run_dir,
        [
            {"record_type": "global_round", "global_round": 1, "algorithm_elapsed_seconds": 5.0},
            {"record_type": "global_round", "global_round": 2, "algorithm_elapsed_seconds": 12.0},
            {"record_type": "global_round", "global_round": 3, "algorithm_elapsed_seconds": 20.0},
        ],
    )
    points = round_duration_trajectory([run_dir], round_kind="global_round")
    assert [p.x for p in points] == [1.0, 2.0, 3.0]
    assert [p.mean for p in points] == pytest.approx([5.0, 7.0, 8.0])
    assert all(p.n == 1 for p in points)


def test_round_duration_trajectory_local_round_pools_independent_agent_counters(
    tmp_path: Path,
) -> None:
    # a1 and a2 each advance their own local_round counter independently;
    # round 1 and round 2 durations must be pooled across both agents at the
    # matching round index, each contributing its own elapsed-time delta.
    run_dir = tmp_path / "run1"
    _write_round_timings(
        run_dir,
        [
            {
                "record_type": "local_round",
                "agent_id": "a1",
                "local_round": 1,
                "algorithm_elapsed_seconds": 3.0,
            },
            {
                "record_type": "local_round",
                "agent_id": "a2",
                "local_round": 1,
                "algorithm_elapsed_seconds": 4.0,
            },
            {
                "record_type": "local_round",
                "agent_id": "a1",
                "local_round": 2,
                "algorithm_elapsed_seconds": 9.0,
            },
            {
                "record_type": "local_round",
                "agent_id": "a2",
                "local_round": 2,
                "algorithm_elapsed_seconds": 11.0,
            },
        ],
    )
    points = round_duration_trajectory([run_dir], round_kind="local_round")
    by_x = {p.x: p for p in points}
    assert by_x[1.0].n == 2
    assert by_x[1.0].mean == pytest.approx((3.0 + 4.0) / 2)
    assert by_x[2.0].n == 2
    assert by_x[2.0].mean == pytest.approx(((9.0 - 3.0) + (11.0 - 4.0)) / 2)


def test_round_duration_trajectory_empty_when_no_runs() -> None:
    assert round_duration_trajectory([], round_kind="global_round") == []


def test_budget_reached_x_values_reports_cutoff_for_a_reached_budget(tmp_path: Path) -> None:
    output_root = tmp_path / "output"
    experiment = build_experiment("exp-fedavg", algorithm="fedavg")
    experiment_dir = populate_output_tree(output_root, tmp_path / "graphs", experiment, seeds=[1])
    run_dir = experiment_dir / "run_seed1"

    cutoffs = budget_reached_x_values([run_dir], budget_name="training_examples")
    assert run_dir in cutoffs
    assert cutoffs[run_dir] >= 0.0


def test_budget_reached_x_values_excludes_runs_where_budget_is_not_applicable(
    tmp_path: Path,
) -> None:
    # local never communicates, so communication_bytes has no checkpoint_manifest
    # row at all for it -- the run must be entirely absent, not defaulted to 0.
    output_root = tmp_path / "output"
    experiment = build_experiment("exp-local", algorithm="local")
    experiment_dir = populate_output_tree(output_root, tmp_path / "graphs", experiment, seeds=[1])
    run_dir = experiment_dir / "run_seed1"

    cutoffs = budget_reached_x_values([run_dir], budget_name="communication_bytes")
    assert run_dir not in cutoffs


def test_budget_reached_x_values_can_report_a_different_x_field(tmp_path: Path) -> None:
    # e.g. the elapsed-seconds value at the moment training_examples was
    # reached, used to scope a resource-usage plot by real time even
    # though the budget itself is measured in steps.
    output_root = tmp_path / "output"
    experiment = build_experiment("exp-fedavg", algorithm="fedavg")
    experiment_dir = populate_output_tree(output_root, tmp_path / "graphs", experiment, seeds=[1])
    run_dir = experiment_dir / "run_seed1"

    steps_cutoff = budget_reached_x_values([run_dir], budget_name="training_examples")
    elapsed_cutoff = budget_reached_x_values(
        [run_dir], budget_name="training_examples", x_field="algorithm_elapsed_seconds"
    )
    assert run_dir in steps_cutoff
    assert run_dir in elapsed_cutoff
    assert steps_cutoff[run_dir] != elapsed_cutoff[run_dir]


def test_async_trajectory_cutoff_by_run_excludes_runs_absent_from_the_mapping(
    tmp_path: Path,
) -> None:
    run_a = tmp_path / "run_a"
    run_b = tmp_path / "run_b"
    _write_async_run(run_a, [(0.0, 0.1), (10.0, 0.5), (20.0, 0.9)])
    _write_async_run(run_b, [(0.0, 0.1), (10.0, 0.4), (20.0, 0.6)])

    # run_b is absent from cutoff_by_run entirely -- it never reached this
    # budget and must be excluded outright, not included with its whole-run data.
    points = async_trajectory(
        [run_a, run_b],
        metric_name="f1_macro",
        aggregation="agent_mean",
        x_field="algorithm_elapsed_seconds",
        cutoff_by_run={run_a: 20.0},
    )
    assert all(p.n == 1 for p in points)
    assert points[-1].mean == pytest.approx(0.9)


def test_async_trajectory_cutoff_by_run_truncates_included_runs(tmp_path: Path) -> None:
    run_a = tmp_path / "run_a"
    _write_async_run(run_a, [(0.0, 0.1), (10.0, 0.5), (20.0, 0.9)])

    points = async_trajectory(
        [run_a],
        metric_name="f1_macro",
        aggregation="agent_mean",
        x_field="algorithm_elapsed_seconds",
        cutoff_by_run={run_a: 10.0},
    )
    assert max(p.x for p in points) == pytest.approx(10.0)
    assert all(p.mean <= 0.5 for p in points)
