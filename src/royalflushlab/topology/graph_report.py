"""LaTeX report of a communication graph's structural properties, written
alongside its GML/PDF/HTML files so a reader can check connectivity and
structure without opening a graph viewer."""

from __future__ import annotations

from pathlib import Path

import networkx as nx

from royalflushlab.analysis.latex import build_table


def graph_properties_table(graph: nx.Graph, *, label: str) -> str:
    """Node/edge counts, degree range/average/maximum, diameter, average
    clustering coefficient, and average shortest-path length.

    Connectivity is validated before this is ever called (every generated
    topology passes through
    :func:`royalflushlab.topology.build._relabel_with_canonical_ids`,
    every custom one through
    :func:`royalflushlab.topology.custom.load_custom_graph`), so
    ``nx.diameter``/``nx.average_shortest_path_length`` are always
    well-defined here (both require a connected graph).
    """
    num_nodes = graph.number_of_nodes()
    num_edges = graph.number_of_edges()
    degrees = [degree for _, degree in graph.degree()]
    min_degree = min(degrees) if degrees else 0
    max_degree = max(degrees) if degrees else 0
    average_degree = sum(degrees) / num_nodes if num_nodes else 0.0
    diameter = nx.diameter(graph) if num_nodes > 0 else 0
    clustering = nx.average_clustering(graph) if num_nodes > 0 else 0.0
    avg_shortest_path = nx.average_shortest_path_length(graph) if num_nodes > 1 else 0.0
    rows = [
        ["Nodes", str(num_nodes)],
        ["Undirected edges", str(num_edges)],
        ["Degree range", f"{min_degree}-{max_degree}"],
        ["Diameter", str(diameter)],
        ["Average degree", f"{average_degree:.4f}"],
        ["Maximum degree", str(max_degree)],
        ["Clustering coefficient", f"{clustering:.4f}"],
        ["Average shortest-path length", f"{avg_shortest_path:.4f}"],
    ]
    return build_table(
        caption=f"Graph properties -- {label}",
        label=f"tab:graph-properties-{label}",
        column_names=["Property", "Value"],
        rows=rows,
    )


def write_graph_properties_report(graph: nx.Graph, *, basename: str, output_dir: Path) -> None:
    """Writes ``{output_dir}/{basename}.tex``, the same filename convention
    as the GML/PDF/HTML files for this graph
    (:func:`royalflushlab.topology.build.graph_basename`)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / f"{basename}.tex").write_text(
        graph_properties_table(graph, label=basename), encoding="utf-8"
    )
