from __future__ import annotations

from pathlib import Path

import networkx as nx

from royalflushlab.config.schemas.topology import TopologyConfig
from royalflushlab.topology.resolve import resolve_topology_graph


def test_resolve_topology_graph_writes_a_report_for_a_custom_topology(tmp_path: Path) -> None:
    graph = nx.cycle_graph(4)
    graph = nx.relabel_nodes(graph, {i: f"a{i + 1}" for i in graph.nodes})
    custom_path = tmp_path / "custom.gml"
    nx.write_gml(graph, custom_path)

    topology = TopologyConfig(
        source="custom",
        seed_policy="fixed",
        name=None,
        k=None,
        p=None,
        seed=None,
        path=str(custom_path),
    )
    graphs_dir = tmp_path / "graphs"

    resolved = resolve_topology_graph(topology, num_agents=4, run_seed=1, graphs_dir=graphs_dir)

    assert set(resolved.nodes) == {"a1", "a2", "a3", "a4"}
    # Custom topologies have no GML/PDF/HTML rendering path of their own,
    # so the report is named from the source GML file's own stem.
    report_path = graphs_dir / "custom.tex"
    assert report_path.exists()
    content = report_path.read_text(encoding="utf-8")
    assert "Nodes & 4" in content
    assert "Undirected edges & 4" in content


def test_resolve_topology_graph_writes_a_report_for_a_generated_topology(tmp_path: Path) -> None:
    topology = TopologyConfig(
        source="generated", seed_policy="fixed", name="ring", k=None, p=None, seed=None, path=None
    )
    graphs_dir = tmp_path / "graphs"

    resolve_topology_graph(topology, num_agents=5, run_seed=1, graphs_dir=graphs_dir)

    report_path = graphs_dir / "ring__n005.tex"
    assert report_path.exists()
    content = report_path.read_text(encoding="utf-8")
    assert "Nodes & 5" in content
    assert "Undirected edges & 5" in content
