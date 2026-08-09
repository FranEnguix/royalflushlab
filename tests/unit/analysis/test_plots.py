from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import patch

import plotly.graph_objects as go
import pytest

from royalflushlab.analysis.aggregate import RunSummary
from royalflushlab.analysis.plots import (
    _add_mean_sd_band,
    _algorithm_color_map,
    plot_confusion_matrix_heatmap,
    plot_final_results_grouped,
    plot_learning_curves_by_distribution,
    plot_message_composition,
    plot_metric_over_axis,
    plot_neighbor_evolution,
    plot_per_class_f1,
    plot_reached_budget_distribution,
    plot_resource_usage_up_to_budget,
    plot_robustness_to_heterogeneity,
    plot_round_duration,
)
from royalflushlab.analysis.scan import ExperimentRecord, RunRecord
from royalflushlab.analysis.trajectories import TrajectoryPoint
from tests.unit.analysis._helpers import RING_TOPOLOGY, build_experiment, populate_output_tree


def test_plot_metric_over_axis_uses_human_readable_labels(tmp_path: Path) -> None:
    captured: list[Any] = []

    def fake_write_image(self, path: str) -> None:
        captured.append(self.layout)
        Path(path).write_bytes(b"")

    with patch("plotly.graph_objects.Figure.write_image", fake_write_image):
        plot_metric_over_axis(
            {},  # no algorithms -> empty figure, but layout is still set
            metric_name="f1_macro",
            x_field="algorithm_elapsed_seconds",
            x_title="Algorithm time (s)",
            output_path=tmp_path / "plot.png",
        )
    assert captured
    layout = captured[0]
    assert layout.yaxis.title.text == "F1 macro"
    assert "f1_macro" not in layout.yaxis.title.text
    assert "F1 macro" in layout.title.text
    assert "f1_macro" not in layout.title.text


def test_plot_message_composition_buckets_into_three_channels(tmp_path: Path) -> None:
    run_dir = tmp_path / "run_seed1"
    (run_dir / "communication").mkdir(parents=True)
    (run_dir / "communication" / "model_sizes.csv").write_text(
        "type,size\nmlp64_32,1000\nepsilon,8\ndegree,4\n", encoding="utf-8"
    )
    (run_dir / "communication" / "messages.csv").write_text(
        "run_id,message_index,type,sender,recipient,global_round,local_round,"
        "consensus_iteration,topic,sent_timestamp\n"
        "run_seed1,1,mlp64_32,a1,a2,1,,,consensus_exchange,2026-01-01T00:00:00Z\n"
        "run_seed1,2,epsilon,a1,a2,1,,,consensus_exchange,2026-01-01T00:00:00Z\n"
        "run_seed1,3,degree,a1,a2,1,,,degree_initial_exchange,2026-01-01T00:00:00Z\n"
        "run_seed1,4,mlp64_32,a2,a1,1,,,server_broadcast,2026-01-01T00:00:00Z\n",
        encoding="utf-8",
    )
    experiment = build_experiment("exp-1", algorithm="local")
    record = ExperimentRecord(
        experiment_id="exp-1",
        experiment=experiment,
        experiment_dir=tmp_path,
        runs=(RunRecord(seed=1, run_dir=run_dir),),
    )

    captured: list[Any] = []

    def fake_write_image(self, path: str) -> None:
        captured.append(self)
        Path(path).write_bytes(b"")

    with patch("plotly.graph_objects.Figure.write_image", fake_write_image):
        plot_message_composition({"col": record}, output_path=tmp_path / "plot.png")

    assert captured
    figure = captured[0]
    trace_names = {trace.name for trace in figure.data}
    # Exactly the 3 channels, regardless of how many distinct topics fed into
    # "model exchange" (consensus_exchange and server_broadcast here).
    assert trace_names == {
        "Epsilon (consensus-learning)",
        "Degree (consensus-weighted)",
        "Model exchange",
    }
    # Byte-count panel: model exchange = 2 messages * 1000 bytes = 2000.
    model_trace = next(t for t in figure.data if t.name == "Model exchange")
    assert list(model_trace.x) == ["CoL"]  # algorithm display name, not "col"
    assert model_trace.y[0] == pytest.approx(2000.0)


def test_plot_round_duration_covers_both_global_and_local_round_algorithms(
    tmp_path: Path,
) -> None:
    # "col" advances a shared global_round; "acol" advances a per-agent
    # local_round -- both must produce a line, reading the round column that
    # matches each algorithm's own AlgorithmInfo.round_kind.
    output_root = tmp_path / "output"
    graphs_dir = tmp_path / "graphs"
    col_experiment = build_experiment(
        "exp-col",
        algorithm={
            "name": "col",
            "params": {"consensus_iterations": 1, "consensus_step_warmup_iterations": 1},
        },
        topology=RING_TOPOLOGY,
    )
    acol_experiment = build_experiment(
        "exp-acol",
        algorithm={
            "name": "acol",
            "params": {"consensus_iterations": 1, "consensus_step_warmup_iterations": 1},
        },
        topology=RING_TOPOLOGY,
        # TINY_BUDGETS crosses training_examples before acol's first interaction
        # ever runs (its atomic unit is one discrete event, not a whole
        # round), so no local_round would ever complete; a larger budget is
        # needed to actually observe at least one completed round.
        budgets={
            "training_examples": 50,
            "algorithm_time_seconds": 3.0,
            "communication_bytes": 100_000,
            "message_count": 50,
        },
    )
    col_dir = populate_output_tree(output_root, graphs_dir, col_experiment, seeds=[1])
    acol_dir = populate_output_tree(output_root, graphs_dir, acol_experiment, seeds=[1])

    record_by_algorithm = {
        "col": ExperimentRecord(
            experiment_id="exp-col",
            experiment=col_experiment,
            experiment_dir=col_dir,
            runs=(RunRecord(seed=1, run_dir=col_dir / "run_seed1"),),
        ),
        "acol": ExperimentRecord(
            experiment_id="exp-acol",
            experiment=acol_experiment,
            experiment_dir=acol_dir,
            runs=(RunRecord(seed=1, run_dir=acol_dir / "run_seed1"),),
        ),
    }

    captured: list[Any] = []

    def fake_write_image(self, path: str) -> None:
        captured.append(self)
        Path(path).write_bytes(b"")

    with patch("plotly.graph_objects.Figure.write_image", fake_write_image):
        plot_round_duration(record_by_algorithm, output_path=tmp_path / "plot.png")

    assert captured
    figure = captured[0]
    # Exclude the unnamed SD-band traces (fill="toself"); acol has multiple
    # agents completing local_round 1 at slightly different times, so n>=2
    # there and a band is drawn alongside the named mean line.
    line_trace_names = {trace.name for trace in figure.data if trace.fill != "toself"}
    assert line_trace_names == {"CoL", "ACoL"}
    assert figure.layout.yaxis.title.text == "Seconds"


def test_plot_per_class_f1_matches_hand_calculation(tmp_path: Path) -> None:
    run_dir = tmp_path / "run_seed1" / "common"
    run_dir.mkdir(parents=True)
    # true class 0: 3 correct, 1 misclassified as class 1 (no class-0 false positives)
    # true class 1: 4 correct, 0 misclassified as class 0
    # class 0: precision=3/3=1.0, recall=3/4=0.75, F1=6/7
    # class 1: precision=4/5=0.8, recall=4/4=1.0, F1=8/9
    header = "checkpoint_id,model_owner_id,class_ids_json,matrix_json\n"
    row = 'e1,a1,"[0,1]","[[3,1],[0,4]]"\n'
    (run_dir / "confusion_matrices.csv").write_text(header + row, encoding="utf-8")

    captured: list[Any] = []

    def fake_write_image(self, path: str) -> None:
        captured.append(self)
        Path(path).write_bytes(b"")

    with patch("plotly.graph_objects.Figure.write_image", fake_write_image):
        plot_per_class_f1(
            tmp_path / "run_seed1",
            checkpoint_id="e1",
            model_owner_id="a1",
            output_path=tmp_path / "plot.png",
        )
    assert captured
    figure = captured[0]
    f1_values = list(figure.data[0].y)
    assert f1_values[0] == pytest.approx(6 / 7)
    assert f1_values[1] == pytest.approx(8 / 9)
    # No classes.csv was written for this run, so labels fall back to the raw
    # numeric class_id -- covered separately by the "_uses_class_labels" test.
    assert list(figure.data[0].x) == ["0", "1"]


def test_plot_per_class_f1_uses_class_labels_when_available(tmp_path: Path) -> None:
    run_dir = tmp_path / "run_seed1" / "common"
    run_dir.mkdir(parents=True)
    header = "checkpoint_id,model_owner_id,class_ids_json,matrix_json\n"
    row = 'e1,a1,"[0,1]","[[3,1],[0,4]]"\n'
    (run_dir / "confusion_matrices.csv").write_text(header + row, encoding="utf-8")
    (tmp_path / "classes.csv").write_text(
        "class_id,class_label\n0,SEKER\n1,BARBUNYA\n", encoding="utf-8"
    )

    captured: list[Any] = []

    def fake_write_image(self, path: str) -> None:
        captured.append(self)
        Path(path).write_bytes(b"")

    with patch("plotly.graph_objects.Figure.write_image", fake_write_image):
        plot_per_class_f1(
            tmp_path / "run_seed1",
            checkpoint_id="e1",
            model_owner_id="a1",
            output_path=tmp_path / "plot.png",
        )
    assert captured
    figure = captured[0]
    # Capitalized: first letter upper, rest lower -- not left all-caps.
    assert list(figure.data[0].x) == ["Seker", "Barbunya"]
    # "a1" rendered as a Unicode subscript, not literally.
    assert figure.layout.title.text == "Per-class F1: a₁"


def test_plot_confusion_matrix_heatmap_uses_class_labels(tmp_path: Path) -> None:
    run_dir = tmp_path / "run_seed1" / "common"
    run_dir.mkdir(parents=True)
    header = "checkpoint_id,model_owner_id,class_ids_json,matrix_json\n"
    row = 'e1,a1,"[0,1]","[[3,1],[0,4]]"\n'
    (run_dir / "confusion_matrices.csv").write_text(header + row, encoding="utf-8")
    (tmp_path / "classes.csv").write_text(
        "class_id,class_label\n0,SEKER\n1,BARBUNYA\n", encoding="utf-8"
    )

    captured: list[Any] = []

    def fake_write_image(self, path: str) -> None:
        captured.append(self)
        Path(path).write_bytes(b"")

    with patch("plotly.graph_objects.Figure.write_image", fake_write_image):
        plot_confusion_matrix_heatmap(
            tmp_path / "run_seed1",
            checkpoint_id="e1",
            model_owner_id="a1",
            output_path=tmp_path / "plot.png",
        )
    assert captured
    figure = captured[0]
    assert list(figure.data[0].x) == ["Seker", "Barbunya"]
    assert list(figure.data[0].y) == ["Seker", "Barbunya"]
    # Title identifies both the agent and the checkpoint used to compute it.
    assert figure.layout.title.text == "Confusion matrix: a₁ (checkpoint e1)"
    # Cell values are annotated directly on the heatmap.
    assert list(figure.data[0].text) == [[3, 1], [0, 4]]


def _summary(f1_macro: float | None = 0.5) -> RunSummary:
    """``f1_macro=None`` models a run whose summary was built for a budget
    it never actually reached, i.e. a metric absent from ``test_metrics``
    -- callers of :func:`load_budget_run_summary` are expected to exclude
    such runs entirely (return value ``None``), but plot-level filtering
    on an empty ``test_metrics`` is exercised here directly for simplicity."""
    return RunSummary(
        seed=1,
        checkpoint_id="e1",
        aggregation="agent_mean",
        test_metrics={"f1_macro": f1_macro} if f1_macro is not None else {},
        validation_metrics={},
        agent_test_f1_macro={},
        worst_agent=None,
        best_agent=None,
        final_message_count=None,
        final_communication_bytes=None,
        model_bytes=0.0,
        control_bytes=0.0,
        wall_time_seconds=None,
        algorithm_time_seconds=None,
        instrumentation_time_seconds=None,
        training_time_seconds=None,
        max_process_rss_bytes=None,
        max_gpu_memory_allocated_bytes=None,
        max_gpu_memory_reserved_bytes=None,
        energy_kwh=None,
        emissions_kgco2eq=None,
    )


def test_plot_reached_budget_distribution_includes_only_qualifying_runs(tmp_path: Path) -> None:
    # "algo_a" reached training_examples (twice, across two runs); "algo_b" never
    # did (e.g. it terminated via a different, slower-to-cross budget), so
    # only algo_a's runs may contribute to the training_examples boxplot.
    runs_by_algorithm = {
        "algo_a": [_summary(0.6), _summary(0.8)],
        "algo_b": [_summary(None)],
    }

    captured: list[Any] = []

    def fake_write_image(self, path: str) -> None:
        captured.append(self)
        Path(path).write_bytes(b"")

    with patch("plotly.graph_objects.Figure.write_image", fake_write_image):
        plot_reached_budget_distribution(
            runs_by_algorithm,
            metric_name="f1_macro",
            budget_name="training_examples",
            output_path=tmp_path / "plot.png",
        )

    assert captured
    figure = captured[0]
    trace_names = {trace.name for trace in figure.data}
    assert trace_names == {"algo_a"}  # algo_b never reached this budget
    assert list(figure.data[0].y) == [0.6, 0.8]


def test_plot_reached_budget_distribution_skips_when_no_run_qualifies(tmp_path: Path) -> None:
    # No run in this cell ever reached communication_bytes (e.g. a cell of
    # non-communicating algorithms) -- write nothing, rather than an empty
    # or misleading figure.
    runs_by_algorithm = {"local": [_summary(None)]}
    output_path = tmp_path / "plot.png"

    plot_reached_budget_distribution(
        runs_by_algorithm,
        metric_name="f1_macro",
        budget_name="communication_bytes",
        output_path=output_path,
    )

    assert not output_path.exists()


def test_write_figure_produces_both_png_and_html(tmp_path: Path) -> None:
    # No mocking here: exercises the real _write_figure PNG+HTML output.
    output_path = tmp_path / "sub" / "plot.png"
    plot_reached_budget_distribution(
        {"local": [_summary(0.5)]},
        metric_name="f1_macro",
        budget_name="training_examples",
        output_path=output_path,
    )
    assert output_path.exists()
    assert output_path.with_suffix(".html").exists()
    assert "plotly" in output_path.with_suffix(".html").read_text(encoding="utf-8").lower()


def test_plot_neighbor_evolution_reads_active_neighbor_counts(tmp_path: Path) -> None:
    run_dir = tmp_path / "run_seed1"
    (run_dir / "common").mkdir(parents=True)
    header = (
        "run_id,agent_id,global_round,local_round,consensus_iteration,updated_at_utc,"
        "algorithm_elapsed_seconds,wall_time_seconds,change_type,neighbors_json\n"
    )
    rows = (
        'run_seed1,a1,0,,0,2026-01-01T00:00:00Z,0.0,0.0,initial,"[""a2"",""a3""]"\n'
        'run_seed1,a2,0,,0,2026-01-01T00:00:00Z,0.0,0.0,initial,"[""a1""]"\n'
    )
    (run_dir / "common" / "neighbors.csv").write_text(header + rows, encoding="utf-8")

    experiment = build_experiment("exp-1", algorithm="local")
    record = ExperimentRecord(
        experiment_id="exp-1",
        experiment=experiment,
        experiment_dir=tmp_path,
        runs=(RunRecord(seed=1, run_dir=run_dir),),
    )

    captured: list[Any] = []

    def fake_write_image(self, path: str) -> None:
        captured.append(self)
        Path(path).write_bytes(b"")

    with patch("plotly.graph_objects.Figure.write_image", fake_write_image):
        plot_neighbor_evolution({"col": record}, output_path=tmp_path / "plot.png")

    assert captured
    figure = captured[0]
    trace_names = {trace.name for trace in figure.data}
    # Algorithm display name ("CoL", not "col") and agent id as a Unicode
    # subscript ("a₁", not "a1") -- reliable mixed with plain text, unlike
    # the LaTeX "$a_1$" form used for GML/pyvis node labels.
    assert "CoL/a₁/seed1" in trace_names
    assert "CoL/a₂/seed1" in trace_names
    sizes_by_name = {trace.name: list(trace.y) for trace in figure.data}
    assert sizes_by_name["CoL/a₁/seed1"] == [2]  # a1 has 2 neighbors
    assert sizes_by_name["CoL/a₂/seed1"] == [1]  # a2 has 1 neighbor


def test_sd_band_leaves_a_gap_at_points_with_undefined_sd() -> None:
    # A point with n < 2 has an unknown SD, not a zero one, so the shaded
    # band must not bridge across it as a zero-width pinch point -- it
    # should split into two separate filled segments either side of the gap.
    points = [
        TrajectoryPoint(x=1.0, n=2, mean=0.5, sd=0.1, median=0.5),
        TrajectoryPoint(x=2.0, n=2, mean=0.6, sd=0.1, median=0.6),
        TrajectoryPoint(x=3.0, n=1, mean=0.7, sd=None, median=0.7),  # gap: undefined SD
        TrajectoryPoint(x=4.0, n=2, mean=0.8, sd=0.1, median=0.8),
        TrajectoryPoint(x=5.0, n=2, mean=0.9, sd=0.1, median=0.9),
    ]
    figure = go.Figure()
    _add_mean_sd_band(figure, points, name="algo")

    band_traces = [t for t in figure.data if t.fill == "toself"]
    assert len(band_traces) == 2  # one segment before the gap, one after

    mean_trace = next(t for t in figure.data if t.fill != "toself")
    assert list(mean_trace.y) == [0.5, 0.6, 0.7, 0.8, 0.9]  # mean line covers every point


def test_algorithm_color_map_is_stable_regardless_of_input_order() -> None:
    forward = _algorithm_color_map(["col", "acol", "fedavg"])
    reversed_order = _algorithm_color_map(["fedavg", "acol", "col"])
    assert forward == reversed_order
    assert len(set(forward.values())) == 3  # each algorithm gets its own color


def test_plot_learning_curves_by_distribution_facets_panels_in_heterogeneity_order(
    tmp_path: Path,
) -> None:
    trajectories_by_distribution = {
        "dirichlet_0.1": {
            "col": [TrajectoryPoint(x=1.0, n=2, mean=0.4, sd=0.1, median=0.4)],
            "fedavg": [TrajectoryPoint(x=1.0, n=2, mean=0.3, sd=0.1, median=0.3)],
        },
        "iid": {
            "col": [TrajectoryPoint(x=1.0, n=2, mean=0.8, sd=0.1, median=0.8)],
            "fedavg": [TrajectoryPoint(x=1.0, n=2, mean=0.7, sd=0.1, median=0.7)],
        },
    }

    captured: list[Any] = []

    def fake_write_image(self, path: str) -> None:
        captured.append(self)
        Path(path).write_bytes(b"")

    with patch("plotly.graph_objects.Figure.write_image", fake_write_image):
        plot_learning_curves_by_distribution(
            trajectories_by_distribution,
            metric_name="f1_macro",
            x_title="Training steps",
            output_path=tmp_path / "plot.png",
        )

    assert captured
    figure = captured[0]
    # IID panel comes first even though "dirichlet_0.1" sorts first alphabetically.
    subplot_titles = [a.text for a in figure.layout.annotations]
    assert subplot_titles == ["IID", "Dirichlet (α=0.1)"]  # noqa: RUF001
    # Same algorithm keeps the same color in both panels.
    col_traces = [t for t in figure.data if t.legendgroup == "col"]
    assert len({t.line.color for t in col_traces}) == 1
    # Each algorithm appears in the legend exactly once, not once per panel.
    legend_shown = [t for t in figure.data if t.showlegend]
    assert {t.legendgroup for t in legend_shown} == {"col", "fedavg"}
    assert len(legend_shown) == 2


def test_plot_learning_curves_by_distribution_skips_writing_when_empty(tmp_path: Path) -> None:
    output_path = tmp_path / "plot.png"
    plot_learning_curves_by_distribution(
        {}, metric_name="f1_macro", x_title="Training steps", output_path=output_path
    )
    assert not output_path.exists()


def test_plot_robustness_to_heterogeneity_orders_x_axis_and_reports_error_bars(
    tmp_path: Path,
) -> None:
    values_by_algorithm = {
        "fedavg": {
            "dirichlet_0.1": [0.4, 0.5],
            "iid": [0.8, 0.9],
            "dirichlet_0.3": [0.6, 0.7],
        }
    }

    captured: list[Any] = []

    def fake_write_image(self, path: str) -> None:
        captured.append(self)
        Path(path).write_bytes(b"")

    with patch("plotly.graph_objects.Figure.write_image", fake_write_image):
        plot_robustness_to_heterogeneity(
            values_by_algorithm,
            metric_name="f1_macro",
            analysis_seed=0,
            output_path=tmp_path / "plot.png",
        )

    assert captured
    figure = captured[0]
    trace = next(t for t in figure.data if t.name == "FedAvg")
    assert list(trace.x) == ["IID", "Dirichlet (α=0.3)", "Dirichlet (α=0.1)"]  # noqa: RUF001
    assert trace.y[0] == pytest.approx(0.85)
    assert trace.error_y.array is not None


def test_plot_robustness_to_heterogeneity_skips_writing_when_no_data(tmp_path: Path) -> None:
    output_path = tmp_path / "plot.png"
    plot_robustness_to_heterogeneity(
        {}, metric_name="f1_macro", analysis_seed=0, output_path=output_path
    )
    assert not output_path.exists()


def test_plot_final_results_grouped_has_one_marker_trace_per_algorithm(tmp_path: Path) -> None:
    values_by_algorithm = {
        "local": {"iid": [0.5, 0.6], "dirichlet_0.1": [0.2, 0.3]},
        "fedavg": {"iid": [0.8, 0.9], "dirichlet_0.1": [0.6, 0.7]},
    }

    captured: list[Any] = []

    def fake_write_image(self, path: str) -> None:
        captured.append(self)
        Path(path).write_bytes(b"")

    with patch("plotly.graph_objects.Figure.write_image", fake_write_image):
        plot_final_results_grouped(
            values_by_algorithm,
            metric_name="f1_macro",
            analysis_seed=0,
            output_path=tmp_path / "plot.png",
        )

    assert captured
    figure = captured[0]
    trace_names = {t.name for t in figure.data}
    assert trace_names == {"Local", "FedAvg"}
    fedavg_trace = next(t for t in figure.data if t.name == "FedAvg")
    assert list(fedavg_trace.x) == ["IID", "Dirichlet (α=0.1)"]  # noqa: RUF001


def test_plot_final_results_grouped_skips_writing_when_no_data(tmp_path: Path) -> None:
    output_path = tmp_path / "plot.png"
    plot_final_results_grouped({}, metric_name="f1_macro", analysis_seed=0, output_path=output_path)
    assert not output_path.exists()


def _write_resource_metrics(run_dir: Path, rows: list[tuple[float, float, float]]) -> None:
    common_dir = run_dir / "common"
    common_dir.mkdir(parents=True, exist_ok=True)
    header = (
        "run_id,record_type,checkpoint_id,activity_scope,agent_id,global_round,local_round,"
        "consensus_iteration,sampled_at_utc,algorithm_elapsed_seconds,wall_time_seconds,"
        "process_cpu_percent,process_rss_bytes,process_vms_bytes,gpu_memory_allocated_bytes,"
        "gpu_memory_reserved_bytes,gpu_device_utilization_percent,gpu_device_memory_used_bytes\n"
    )
    lines = [header]
    for elapsed, rss, gpu in rows:
        lines.append(
            f"run,sample,,global,a1,,,,{2026}-01-01T00:00:00Z,{elapsed},{elapsed},"
            f"1.0,{rss},{rss},{gpu},{gpu},1.0,{gpu}\n"
        )
    (common_dir / "resource_metrics.csv").write_text("".join(lines), encoding="utf-8")


def test_plot_resource_usage_up_to_budget_excludes_samples_beyond_cutoff(tmp_path: Path) -> None:
    run_dir = tmp_path / "run_seed1"
    _write_resource_metrics(
        run_dir,
        [(1.0, 1_000.0, 100.0), (2.0, 5_000.0, 900.0)],  # 5000/900 come after the cutoff
    )
    experiment = build_experiment("exp-1", algorithm="local")
    record = ExperimentRecord(
        experiment_id="exp-1",
        experiment=experiment,
        experiment_dir=tmp_path,
        runs=(RunRecord(seed=1, run_dir=run_dir),),
    )

    captured: list[Any] = []

    def fake_write_image(self, path: str) -> None:
        captured.append(self)
        Path(path).write_bytes(b"")

    with patch("plotly.graph_objects.Figure.write_image", fake_write_image):
        plot_resource_usage_up_to_budget(
            {"local": record},
            elapsed_cutoff_by_run={run_dir: 1.5},
            output_path=tmp_path / "plot.png",
        )

    assert captured
    figure = captured[0]
    cpu_trace = next(t for t in figure.data if t.name == "Mean CPU utilization (%)")
    assert list(cpu_trace.y) == pytest.approx([1.0])  # only the pre-cutoff sample counts
    rss_trace = next(t for t in figure.data if t.name == "Max RAM used (bytes)")
    assert list(rss_trace.y) == [1_000.0]  # only the pre-cutoff sample counts
    gpu_trace = next(t for t in figure.data if t.name == "Max GPU memory allocated (bytes)")
    assert list(gpu_trace.y) == [100.0]


def test_plot_resource_usage_up_to_budget_omits_gpu_trace_on_cpu_only_device(
    tmp_path: Path,
) -> None:
    # device: cpu runs have every GPU field hard-None by construction
    # (artifacts/resource_metrics.py's sample_resources) -- a flat all-zero
    # "Max GPU memory allocated" bar would carry no real information, so the
    # trace must be omitted entirely rather than rendered as misleading zeros.
    run_dir = tmp_path / "run_seed1"
    common_dir = run_dir / "common"
    common_dir.mkdir(parents=True)
    (common_dir / "resource_metrics.csv").write_text(
        "run_id,record_type,checkpoint_id,activity_scope,agent_id,global_round,local_round,"
        "consensus_iteration,sampled_at_utc,algorithm_elapsed_seconds,wall_time_seconds,"
        "process_cpu_percent,process_rss_bytes,process_vms_bytes,gpu_memory_allocated_bytes,"
        "gpu_memory_reserved_bytes,gpu_device_utilization_percent,gpu_device_memory_used_bytes\n"
        "run,sample,,global,a1,,,,2026-01-01T00:00:00Z,1.0,1.0,2.0,1000,1000,,,,\n",
        encoding="utf-8",
    )
    experiment = build_experiment("exp-1", algorithm="local")
    record = ExperimentRecord(
        experiment_id="exp-1",
        experiment=experiment,
        experiment_dir=tmp_path,
        runs=(RunRecord(seed=1, run_dir=run_dir),),
    )

    captured: list[Any] = []

    def fake_write_image(self, path: str) -> None:
        captured.append(self)
        Path(path).write_bytes(b"")

    with patch("plotly.graph_objects.Figure.write_image", fake_write_image):
        plot_resource_usage_up_to_budget(
            {"local": record},
            elapsed_cutoff_by_run={run_dir: 1.5},
            output_path=tmp_path / "plot.png",
        )

    assert captured
    figure = captured[0]
    trace_names = {t.name for t in figure.data}
    assert trace_names == {"Mean CPU utilization (%)", "Max RAM used (bytes)"}
    assert "Max GPU memory allocated (bytes)" not in trace_names


def test_plot_resource_usage_up_to_budget_excludes_runs_absent_from_cutoff_mapping(
    tmp_path: Path,
) -> None:
    # This run never reached the budget in question, so it must contribute
    # nothing at all -- not be silently treated as cutoff-at-zero.
    run_dir = tmp_path / "run_seed1"
    _write_resource_metrics(run_dir, [(1.0, 1_000.0, 100.0)])
    experiment = build_experiment("exp-1", algorithm="local")
    record = ExperimentRecord(
        experiment_id="exp-1",
        experiment=experiment,
        experiment_dir=tmp_path,
        runs=(RunRecord(seed=1, run_dir=run_dir),),
    )
    output_path = tmp_path / "plot.png"

    plot_resource_usage_up_to_budget(
        {"local": record}, elapsed_cutoff_by_run={}, output_path=output_path
    )

    assert not output_path.exists()
