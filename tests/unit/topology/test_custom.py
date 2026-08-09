from __future__ import annotations

from pathlib import Path

import networkx as nx
import pytest

from royalflushlab.topology.custom import CustomTopologyError, load_custom_graph


def _write_gml(path: Path, graph: nx.Graph) -> None:
    nx.write_gml(graph, path)


def test_load_valid_custom_graph(tmp_path: Path) -> None:
    graph = nx.cycle_graph(4)
    graph = nx.relabel_nodes(graph, {i: f"a{i + 1}" for i in graph.nodes})
    path = tmp_path / "custom.gml"
    _write_gml(path, graph)

    loaded = load_custom_graph(path, expected_num_agents=4)
    assert set(loaded.nodes) == {"a1", "a2", "a3", "a4"}


def test_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(CustomTopologyError):
        load_custom_graph(tmp_path / "missing.gml", expected_num_agents=4)


def test_wrong_node_count_raises(tmp_path: Path) -> None:
    graph = nx.cycle_graph(3)
    graph = nx.relabel_nodes(graph, {i: f"a{i + 1}" for i in graph.nodes})
    path = tmp_path / "custom.gml"
    _write_gml(path, graph)
    with pytest.raises(CustomTopologyError, match="nodes, expected"):
        load_custom_graph(path, expected_num_agents=4)


def test_disconnected_graph_raises(tmp_path: Path) -> None:
    graph = nx.Graph()
    graph.add_nodes_from(["a1", "a2", "a3", "a4"])
    graph.add_edge("a1", "a2")  # a3, a4 isolated -> disconnected
    path = tmp_path / "custom.gml"
    _write_gml(path, graph)
    with pytest.raises(CustomTopologyError, match="not connected"):
        load_custom_graph(path, expected_num_agents=4)


def test_non_canonical_node_ids_raise(tmp_path: Path) -> None:
    graph = nx.cycle_graph(3)
    graph = nx.relabel_nodes(graph, {0: "node1", 1: "node2", 2: "node3"})
    path = tmp_path / "custom.gml"
    _write_gml(path, graph)
    with pytest.raises(CustomTopologyError, match="non-canonical"):
        load_custom_graph(path, expected_num_agents=3)


def test_gap_in_agent_numbering_raises(tmp_path: Path) -> None:
    graph = nx.cycle_graph(3)
    graph = nx.relabel_nodes(graph, {0: "a1", 1: "a2", 2: "a5"})
    path = tmp_path / "custom.gml"
    _write_gml(path, graph)
    with pytest.raises(CustomTopologyError, match="do not match"):
        load_custom_graph(path, expected_num_agents=3)
