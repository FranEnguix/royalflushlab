"""Custom GML topology validation.

A custom topology is referenced by path and is never copied or embedded
into the concrete experiment or its outputs; only the path is retained.
"""

from __future__ import annotations

from pathlib import Path

import networkx as nx

from royalflushlab.topology.naming import index_of


class CustomTopologyError(ValueError):
    """Raised when a custom GML topology file is invalid or incompatible."""


def load_custom_graph(path: Path, *, expected_num_agents: int) -> nx.Graph:
    """Load and validate a custom GML topology.

    Raises:
        CustomTopologyError: if the file is missing, unreadable, not
            connected, does not use canonical ``a1..an`` node identifiers,
            or its node count does not match ``expected_num_agents``.
    """
    if not path.exists():
        raise CustomTopologyError(f"Custom topology file '{path}' does not exist.")
    try:
        graph = nx.read_gml(path)
    except Exception as exc:
        raise CustomTopologyError(f"Custom topology file '{path}' is not valid GML: {exc}") from exc

    graph = nx.Graph(graph)  # normalize to a simple undirected graph
    if graph.number_of_nodes() != expected_num_agents:
        raise CustomTopologyError(
            f"Custom topology '{path}' has {graph.number_of_nodes()} nodes, expected "
            f"{expected_num_agents} (num_agents)."
        )
    if not nx.is_connected(graph):
        raise CustomTopologyError(f"Custom topology '{path}' is not connected.")

    for node in graph.nodes:
        try:
            index_of(str(node))
        except ValueError as exc:
            raise CustomTopologyError(
                f"Custom topology '{path}' has non-canonical node identifier '{node}'; "
                "nodes must be named 'a1'..'an'."
            ) from exc

    expected_ids = {f"a{i}" for i in range(1, expected_num_agents + 1)}
    if set(graph.nodes) != expected_ids:
        raise CustomTopologyError(
            f"Custom topology '{path}' node identifiers {sorted(graph.nodes)} do not match "
            f"the expected set 'a1'..'a{expected_num_agents}'."
        )
    return graph
