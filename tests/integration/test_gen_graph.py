from __future__ import annotations

from pathlib import Path

import networkx as nx
from typer.testing import CliRunner

from royalflushlab.cli import app

runner = CliRunner()


def _assert_nonempty(path: Path) -> None:
    assert path.exists(), f"{path} does not exist"
    assert path.stat().st_size > 0, f"{path} is empty"


def test_gen_graph_ring_smoke(tmp_path: Path) -> None:
    output = tmp_path / "graph-smoke"
    result = runner.invoke(
        app,
        [
            "gen-graph",
            "--topology",
            "ring",
            "--num-agents",
            "4",
            "--seed",
            "42",
            "--output",
            str(output),
        ],
    )
    assert result.exit_code == 0, result.output
    _assert_nonempty(output / "ring__n004.gml")
    _assert_nonempty(output / "ring__n004.pdf")
    _assert_nonempty(output / "ring__n004.html")
    _assert_nonempty(output / "ring__n004.tex")


def test_gen_graph_complete_example(tmp_path: Path) -> None:
    output = tmp_path / "graphs"
    result = runner.invoke(
        app, ["gen-graph", "--topology", "complete", "--num-agents", "10", "--output", str(output)]
    )
    assert result.exit_code == 0, result.output
    _assert_nonempty(output / "complete__n010.gml")
    _assert_nonempty(output / "complete__n010.pdf")
    _assert_nonempty(output / "complete__n010.html")
    _assert_nonempty(output / "complete__n010.tex")


def test_gen_graph_small_world_example(tmp_path: Path) -> None:
    output = tmp_path / "graphs"
    result = runner.invoke(
        app,
        [
            "gen-graph",
            "--topology",
            "small_world",
            "--num-agents",
            "10",
            "--seed",
            "42",
            "--k",
            "4",
            "--p",
            "0.2",
            "--output",
            str(output),
        ],
    )
    assert result.exit_code == 0, result.output
    _assert_nonempty(output / "small_world__n010__seed42__k4__p0.2.gml")
    _assert_nonempty(output / "small_world__n010__seed42__k4__p0.2.pdf")
    _assert_nonempty(output / "small_world__n010__seed42__k4__p0.2.html")
    _assert_nonempty(output / "small_world__n010__seed42__k4__p0.2.tex")


def test_gen_graph_writes_a_graph_properties_report_with_correct_values(tmp_path: Path) -> None:
    # A 5-node ring: 5 nodes, 5 edges, every node has degree 2, and the
    # diameter of an n-cycle is floor(n/2) = 2.
    output = tmp_path / "graphs"
    result = runner.invoke(
        app, ["gen-graph", "--topology", "ring", "--num-agents", "5", "--output", str(output)]
    )
    assert result.exit_code == 0, result.output
    report = (output / "ring__n005.tex").read_text(encoding="utf-8")
    assert "Nodes & 5" in report
    assert "Undirected edges & 5" in report
    assert "Degree range & 2-2" in report
    assert "Diameter & 2" in report
    assert "Average degree & 2.0000" in report
    assert "Maximum degree & 2" in report
    assert "Clustering coefficient & 0.0000" in report
    assert "Average shortest-path length & 1.5000" in report


def test_gen_graph_gml_readable_and_matches_expected_structure(tmp_path: Path) -> None:
    output = tmp_path / "graphs"
    runner.invoke(
        app, ["gen-graph", "--topology", "ring", "--num-agents", "5", "--output", str(output)]
    )
    graph = nx.read_gml(output / "ring__n005.gml")
    assert set(graph.nodes) == {"a1", "a2", "a3", "a4", "a5"}
    assert graph.number_of_edges() == 5


def test_gen_graph_reproducible_from_seed(tmp_path: Path) -> None:
    output_a = tmp_path / "a"
    output_b = tmp_path / "b"
    for output in (output_a, output_b):
        result = runner.invoke(
            app,
            [
                "gen-graph",
                "--topology",
                "small_world",
                "--num-agents",
                "8",
                "--seed",
                "7",
                "--k",
                "2",
                "--p",
                "0.3",
                "--output",
                str(output),
            ],
        )
        assert result.exit_code == 0, result.output
    graph_a = nx.read_gml(output_a / "small_world__n008__seed7__k2__p0.3.gml")
    graph_b = nx.read_gml(output_b / "small_world__n008__seed7__k2__p0.3.gml")
    assert set(graph_a.edges()) == set(graph_b.edges())


def test_gen_graph_reuses_matching_existing_file(tmp_path: Path) -> None:
    output = tmp_path / "graphs"
    runner.invoke(
        app, ["gen-graph", "--topology", "ring", "--num-agents", "5", "--output", str(output)]
    )
    gml_path = output / "ring__n005.gml"
    first_mtime = gml_path.stat().st_mtime_ns

    result = runner.invoke(
        app, ["gen-graph", "--topology", "ring", "--num-agents", "5", "--output", str(output)]
    )
    assert result.exit_code == 0
    assert "Reusing existing matching graph" in result.output
    assert gml_path.stat().st_mtime_ns == first_mtime
    # The report is cheap enough to always (re)write, even on the reuse path.
    _assert_nonempty(output / "ring__n005.tex")


def test_gen_graph_invalid_topology_fails(tmp_path: Path) -> None:
    result = runner.invoke(
        app,
        [
            "gen-graph",
            "--topology",
            "not_a_topology",
            "--num-agents",
            "5",
            "--output",
            str(tmp_path),
        ],
    )
    assert result.exit_code != 0


def test_gen_graph_invalid_num_agents_fails(tmp_path: Path) -> None:
    result = runner.invoke(
        app, ["gen-graph", "--topology", "ring", "--num-agents", "2", "--output", str(tmp_path)]
    )
    assert result.exit_code != 0


def test_gen_graph_small_world_missing_k_p_fails(tmp_path: Path) -> None:
    result = runner.invoke(
        app,
        [
            "gen-graph",
            "--topology",
            "small_world",
            "--num-agents",
            "10",
            "--seed",
            "1",
            "--output",
            str(tmp_path),
        ],
    )
    assert result.exit_code != 0
