"""Deterministic construction of generated communication-graph topologies."""

from __future__ import annotations

import networkx as nx

from royalflushlab.topology.naming import display_label, internal_id

GENERATED_TOPOLOGY_NAMES: tuple[str, ...] = ("complete", "ring", "small_world")


class TopologyBuildError(ValueError):
    """Raised when a topology cannot be built for the given parameters."""


def _relabel_with_canonical_ids(graph: nx.Graph) -> nx.Graph:
    """Relabel integer nodes ``0..n-1`` to canonical ``a1..an`` and attach display labels.

    Also the single choke point every generated topology passes through, so
    it doubles as a connectivity safety net: every experiment's
    communication graph must be connected (an agent with no path to another
    agent could never participate in consensus with it), regardless of
    topology kind.
    """
    if graph.number_of_nodes() > 0 and not nx.is_connected(graph):
        raise TopologyBuildError(
            "Generated topology is not connected -- every agent must have a path to every "
            "other agent for a valid communication graph."
        )
    mapping = {node: internal_id(node + 1) for node in graph.nodes}
    relabeled = nx.relabel_nodes(graph, mapping)
    for node in relabeled.nodes:
        index = int(node[1:])
        relabeled.nodes[node]["display_label"] = display_label(index)
    return relabeled


def build_complete(num_agents: int) -> nx.Graph:
    if num_agents < 2:
        raise TopologyBuildError("complete topology requires at least 2 agents.")
    return _relabel_with_canonical_ids(nx.complete_graph(num_agents))


def build_ring(num_agents: int) -> nx.Graph:
    if num_agents < 3:
        raise TopologyBuildError("ring topology requires at least 3 agents.")
    return _relabel_with_canonical_ids(nx.cycle_graph(num_agents))


def build_small_world(num_agents: int, *, k: int, p: float, seed: int) -> nx.Graph:
    if k % 2 != 0:
        raise TopologyBuildError("small_world 'k' must be even.")
    if not (0 < k < num_agents):
        raise TopologyBuildError("small_world 'k' must satisfy 0 < k < num_agents.")
    if not (0.0 <= p <= 1.0):
        raise TopologyBuildError("small_world 'p' must be in [0, 1].")
    # connected_watts_strogatz_graph (not plain watts_strogatz_graph) since
    # rewiring can disconnect the ring lattice, especially at higher 'p';
    # every experiment's communication graph must be connected. It retries
    # deterministically from the same seeded random state, so reproducibility
    # is unaffected; it raises if no connected graph is found within `tries`.
    try:
        graph = nx.connected_watts_strogatz_graph(num_agents, k, p, seed=seed)
    except nx.NetworkXError as exc:
        raise TopologyBuildError(
            f"Could not generate a connected small_world graph for num_agents={num_agents}, "
            f"k={k}, p={p}, seed={seed} within the retry limit."
        ) from exc
    return _relabel_with_canonical_ids(graph)


def build_topology(
    name: str,
    num_agents: int,
    *,
    k: int | None = None,
    p: float | None = None,
    seed: int | None = None,
) -> nx.Graph:
    if name == "complete":
        return build_complete(num_agents)
    if name == "ring":
        return build_ring(num_agents)
    if name == "small_world":
        if k is None or p is None or seed is None:
            raise TopologyBuildError("small_world requires 'k', 'p', and 'seed'.")
        return build_small_world(num_agents, k=k, p=p, seed=seed)
    raise TopologyBuildError(f"Unknown generated topology '{name}'.")


def graph_basename(
    name: str,
    num_agents: int,
    *,
    k: int | None = None,
    p: float | None = None,
    seed: int | None = None,
) -> str:
    """Documented filename convention, without extension.

    Examples: ``complete__n010``, ``ring__n010``, ``small_world__n010__seed42__k4__p0.2``.
    """
    base = f"{name}__n{num_agents:03d}"
    if name == "small_world":
        base += f"__seed{seed}__k{k}__p{p}"
    return base
