"""Readability guarantees of the analysis plots with a full set of algorithms."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import plotly.graph_objects as go
import pytest

from royalflushlab.analysis.plots import (
    plot_coalition_evolution,
    plot_final_results_grouped,
    plot_message_composition,
    plot_metric_over_axis,
    plot_neighbor_evolution,
    plot_reached_budget_distribution,
    plot_robustness_to_heterogeneity,
    plot_round_duration,
    plot_worst_vs_mean_agent,
)
from royalflushlab.analysis.resource_plots import plot_resource_usage_up_to_budget
from royalflushlab.analysis.scan import ExperimentRecord, RunRecord
from royalflushlab.analysis.trajectories import TrajectoryPoint
from royalflushlab.registries.algorithms import ALGORITHM_FAMILIES
from tests.unit.analysis._helpers import build_experiment
from tests.unit.analysis.test_plots import _summary, _write_resource_metrics

ALL_ALGORITHMS = sorted({*ALGORITHM_FAMILIES["baselines_all"], *ALGORITHM_FAMILIES["col_vs_cowl"]})


def _record(run_dir: Path) -> ExperimentRecord:
    return ExperimentRecord(
        experiment_id="exp-1",
        experiment=build_experiment("exp-1", algorithm="local"),
        experiment_dir=run_dir.parent,
        runs=(RunRecord(seed=1, run_dir=run_dir),),
    )


def _write_neighbors(run_dir: Path, rows: list[tuple[str, str]]) -> None:
    (run_dir / "common").mkdir(parents=True)
    lines = [f'{agent_id},"{neighbors}"\n' for agent_id, neighbors in rows]
    (run_dir / "common" / "neighbors.csv").write_text(
        "agent_id,neighbors_json\n" + "".join(lines), encoding="utf-8"
    )


def _assert_one_color_per_algorithm(figure: go.Figure, attribute: str) -> None:
    colors = {t.name: getattr(t, attribute).color for t in figure.data if t.name}
    assert len(colors) == len(ALL_ALGORITHMS) == 18
    assert None not in colors.values()
    assert len(set(colors.values())) == len(ALL_ALGORITHMS)


def test_message_composition_uses_the_legend_color_in_both_panels(
    tmp_path: Path, figures: list[go.Figure]
) -> None:
    plot_message_composition({"col": _record(tmp_path / "r")}, output_path=tmp_path / "p.png")

    colors_by_channel: dict[str, list[str | None]] = {}
    for trace in figures[0].data:
        colors_by_channel.setdefault(trace.name, []).append(trace.marker.color)
    assert len(colors_by_channel) == 3
    for colors in colors_by_channel.values():
        assert len(colors) == 2
        assert colors[0] is not None
        assert colors[0] == colors[1]
    assert len({colors[0] for colors in colors_by_channel.values()}) == 3


def _write_messages(run_dir: Path, counts: dict[str, int]) -> None:
    folder = run_dir / "communication"
    folder.mkdir(parents=True)
    (folder / "model_sizes.csv").write_text(
        "type,size\nmlp64_32,1000\nepsilon,8\ndegree,4\n", encoding="utf-8"
    )
    rows = [f"{name}\n" for name, count in counts.items() for _ in range(count)]
    (folder / "messages.csv").write_text("type\n" + "".join(rows), encoding="utf-8")


def test_control_messages_have_their_own_log_panel(
    tmp_path: Path, figures: list[go.Figure]
) -> None:
    _write_messages(tmp_path / "col", {"mlp64_32": 200, "epsilon": 200})
    _write_messages(tmp_path / "cowl", {"mlp64_32": 200, "degree": 2})
    records = {name: _record(tmp_path / name) for name in ("col", "cowl")}

    plot_message_composition(records, output_path=tmp_path / "p.png")

    figure = figures[0]
    assert figure.layout.yaxis3.type == "log"
    assert figure.layout.yaxis3.range[0] <= 0  # a single message still has a visible bar
    assert figure.layout.yaxis.type != "log"
    assert figure.layout.yaxis2.type != "log"
    control = {t.name: t for t in figure.data if t.yaxis == "y3"}
    assert set(control) == {"Epsilon (consensus-learning)", "Degree (consensus-weighted)"}
    # A log axis cannot show zero, so an unused channel is missing, not zero.
    assert list(control["Epsilon (consensus-learning)"].y) == [200, None]
    assert list(control["Degree (consensus-weighted)"].y) == [None, 2]
    colors = {t.marker.color for t in figure.data if t.name == "Degree (consensus-weighted)"}
    assert len(colors) == 1
    assert len([t for t in figure.data if t.showlegend]) == 3


def test_control_panel_is_omitted_without_control_messages(
    tmp_path: Path, figures: list[go.Figure]
) -> None:
    _write_messages(tmp_path / "fedavg", {"mlp64_32": 5})

    plot_message_composition(
        {"fedavg": _record(tmp_path / "fedavg")}, output_path=tmp_path / "p.png"
    )

    titles = [a.text for a in figures[0].layout.annotations]
    assert titles == ["Bytes by channel", "Messages by channel"]


def test_resource_usage_separates_cpu_time_from_memory(
    tmp_path: Path, figures: list[go.Figure]
) -> None:
    run_dir = tmp_path / "run_seed1"
    _write_resource_metrics(run_dir, [(1.0, 570_000_000.0, 100_000_000.0)])

    plot_resource_usage_up_to_budget(
        {"local": _record(run_dir)},
        elapsed_cutoff_by_run={run_dir: 1.0},
        output_path=tmp_path / "p.png",
    )

    traces = {t.name: t for t in figures[0].data}
    cpu = traces["Mean CPU time (s)"]
    ram = traces["Mean peak RAM above start (MB)"]
    gpu = traces["Mean peak GPU memory allocated (MB)"]
    assert cpu.yaxis != ram.yaxis
    assert ram.yaxis == gpu.yaxis
    assert list(ram.y) == [570.0]
    assert list(gpu.y) == [100.0]


@pytest.mark.parametrize("plot_name", ["metric", "round_duration"])
def test_trajectory_plots_give_every_algorithm_its_own_color(
    plot_name: str, tmp_path: Path, figures: list[go.Figure]
) -> None:
    records = {name: _record(tmp_path / name) for name in ALL_ALGORITHMS}
    points = [TrajectoryPoint(x=float(x), n=2, mean=0.5, sd=0.1, median=0.5) for x in (1, 2)]
    module = "royalflushlab.analysis.plots"
    with (
        patch(f"{module}.async_trajectory", return_value=points),
        patch(f"{module}.round_duration_trajectory", return_value=points),
    ):
        if plot_name == "metric":
            plot_metric_over_axis(
                records,
                metric_name="f1_macro",
                x_field="algorithm_elapsed_seconds",
                x_title="Time",
                output_path=tmp_path / "p.png",
            )
        else:
            plot_round_duration(records, output_path=tmp_path / "p.png")

    _assert_one_color_per_algorithm(figures[0], "line")
    band_colors = {t.fillcolor for t in figures[0].data if t.fill == "toself"}
    assert len(band_colors) == 18
    # A gap between legend groups pushes the last algorithms out of the image.
    assert figures[0].layout.legend.tracegroupgap == 0


def test_summary_plots_give_every_algorithm_its_own_color(
    tmp_path: Path, figures: list[go.Figure]
) -> None:
    runs = {
        name: [replace(_summary(0.5), agent_test_f1_macro={"a1": 0.4})] for name in ALL_ALGORITHMS
    }
    values = {name: {"iid": [0.5, 0.6]} for name in ALL_ALGORITHMS}
    output_path = tmp_path / "p.png"

    plot_reached_budget_distribution(
        runs, metric_name="f1_macro", budget_name="training_examples", output_path=output_path
    )
    plot_worst_vs_mean_agent(runs, output_path=output_path)
    plot_final_results_grouped(
        values, metric_name="f1_macro", analysis_seed=0, output_path=output_path
    )
    plot_robustness_to_heterogeneity(
        values, metric_name="f1_macro", analysis_seed=0, output_path=output_path
    )

    for figure in figures[:3]:
        _assert_one_color_per_algorithm(figure, "marker")
    _assert_one_color_per_algorithm(figures[3], "line")


def test_coalition_evolution_averages_agents_within_a_seed_before_seeds(
    tmp_path: Path, figures: list[go.Figure]
) -> None:
    # Seed 1 has two agents (mean 2.0) and seed 2 has one (4.0). Pooling the
    # three agents would give 2.67; one value per seed gives 3.0.
    runs = [
        replace(_summary(), seed=1, coalition_sizes={"a1": [(1, 0), (2, 0)], "a2": [(3, 0)]}),
        replace(_summary(), seed=2, coalition_sizes={"a1": [(4, 0)]}),
    ]

    plot_coalition_evolution({"sim_sacoal_kappa": runs}, output_path=tmp_path / "p.png")

    lines = [t for t in figures[0].data if t.fill != "toself"]
    assert [t.name for t in lines] == ["Sim-SACoaL-κ"]
    assert list(lines[0].x) == [0, 1]
    assert list(lines[0].y) == pytest.approx([3.0, 2.0])


def test_coalition_evolution_writes_nothing_without_coalitions(tmp_path: Path) -> None:
    output_path = tmp_path / "p.png"
    plot_coalition_evolution({"col": [_summary()]}, output_path=output_path)
    assert not output_path.exists()


def test_neighbor_evolution_is_skipped_for_a_static_topology(tmp_path: Path) -> None:
    run_dir = tmp_path / "run_seed1"
    _write_neighbors(run_dir, [("a1", '[""a2""]'), ("a2", '[""a1""]')])
    output_path = tmp_path / "p.png"

    plot_neighbor_evolution({"col": _record(run_dir)}, output_path=output_path)

    assert not output_path.exists()


def test_neighbor_evolution_plots_the_mean_when_the_topology_changes(
    tmp_path: Path, figures: list[go.Figure]
) -> None:
    run_dir = tmp_path / "run_seed1"
    _write_neighbors(run_dir, [("a1", '[""a2"",""a3""]'), ("a2", '[""a1""]'), ("a1", '[""a2""]')])

    plot_neighbor_evolution({"col": _record(run_dir)}, output_path=tmp_path / "p.png")

    assert [t.name for t in figures[0].data] == ["CoL"]
    assert list(figures[0].data[0].y) == pytest.approx([1.5, 1.0])
