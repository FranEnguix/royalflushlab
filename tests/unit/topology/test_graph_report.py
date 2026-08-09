from __future__ import annotations

from pathlib import Path

import networkx as nx

from royalflushlab.topology.graph_report import (
    graph_properties_table,
    write_graph_properties_report,
)


def test_graph_properties_table_reports_correct_values_for_a_path_graph() -> None:
    # A 4-node path (0-1-2-3): 4 nodes, 3 edges, degrees [1, 2, 2, 1]
    # (min=1, max=2, mean=1.5), diameter=3 (the distance from node 0 to
    # node 3), no triangles possible (clustering=0), mean shortest-path
    # length 10/6 over all 6 pairs.
    graph = nx.path_graph(4)

    table = graph_properties_table(graph, label="path_n004")

    assert "Nodes & 4" in table
    assert "Undirected edges & 3" in table
    assert "Degree range & 1-2" in table
    assert "Diameter & 3" in table
    assert "Average degree & 1.5000" in table
    assert "Maximum degree & 2" in table
    assert "Clustering coefficient & 0.0000" in table
    assert "Average shortest-path length & 1.6667" in table
    assert r"\caption{Graph properties -- path\_n004}" in table
    assert r"\label{tab:graph-properties-path_n004}" in table


def test_graph_properties_table_reports_correct_values_for_a_complete_graph() -> None:
    # K5: 5 nodes, 10 edges, every node has degree 4, diameter 1 and mean
    # shortest-path length 1 (every pair of nodes is directly connected),
    # clustering 1 (every neighborhood is itself fully connected).
    graph = nx.complete_graph(5)

    table = graph_properties_table(graph, label="complete_n005")

    assert "Nodes & 5" in table
    assert "Undirected edges & 10" in table
    assert "Degree range & 4-4" in table
    assert "Diameter & 1" in table
    assert "Average degree & 4.0000" in table
    assert "Maximum degree & 4" in table
    assert "Clustering coefficient & 1.0000" in table
    assert "Average shortest-path length & 1.0000" in table


def test_write_graph_properties_report_writes_the_expected_filename(tmp_path: Path) -> None:
    graph = nx.cycle_graph(6)
    output_dir = tmp_path / "graphs"

    write_graph_properties_report(graph, basename="ring__n006", output_dir=output_dir)

    report_path = output_dir / "ring__n006.tex"
    assert report_path.exists()
    content = report_path.read_text(encoding="utf-8")
    assert "Nodes & 6" in content
    assert "Undirected edges & 6" in content
