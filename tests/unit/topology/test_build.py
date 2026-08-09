from __future__ import annotations

import networkx as nx
import pytest

from royalflushlab.topology.build import (
    TopologyBuildError,
    _relabel_with_canonical_ids,
    build_complete,
    build_ring,
    build_small_world,
    build_topology,
    graph_basename,
)


def test_complete_graph_structure() -> None:
    g = build_complete(5)
    assert set(g.nodes) == {"a1", "a2", "a3", "a4", "a5"}
    assert g.number_of_edges() == 5 * 4 // 2
    assert all(d == 4 for _, d in g.degree())
    assert nx.is_connected(g)


def test_ring_graph_structure() -> None:
    g = build_ring(6)
    assert g.number_of_edges() == 6
    assert all(d == 2 for _, d in g.degree())
    assert nx.is_connected(g)


def test_ring_requires_at_least_three_agents() -> None:
    with pytest.raises(TopologyBuildError):
        build_ring(2)


def test_complete_requires_at_least_two_agents() -> None:
    with pytest.raises(TopologyBuildError):
        build_complete(1)


def test_small_world_is_connected_and_reproducible() -> None:
    g1 = build_small_world(10, k=4, p=0.2, seed=42)
    g2 = build_small_world(10, k=4, p=0.2, seed=42)
    assert nx.is_connected(g1)
    assert set(g1.edges()) == set(g2.edges())


def test_small_world_uses_connected_variant_where_plain_would_disconnect() -> None:
    # n=20, k=2, p=0.9, seed=8: confirmed (via direct nx.watts_strogatz_graph
    # probing) to produce a DISCONNECTED graph with the plain generator.
    # build_small_world must still return a connected graph for this exact
    # input by using nx.connected_watts_strogatz_graph internally.
    plain = nx.watts_strogatz_graph(20, 2, 0.9, seed=8)
    assert not nx.is_connected(plain)  # confirms the input actually exercises the fix
    g = build_small_world(20, k=2, p=0.9, seed=8)
    assert nx.is_connected(g)


def test_small_world_different_seed_can_change_structure() -> None:
    g1 = build_small_world(20, k=4, p=0.5, seed=1)
    g2 = build_small_world(20, k=4, p=0.5, seed=2)
    assert set(g1.edges()) != set(g2.edges())


def test_small_world_rejects_odd_k() -> None:
    with pytest.raises(TopologyBuildError):
        build_small_world(10, k=3, p=0.2, seed=1)


def test_small_world_rejects_k_too_large() -> None:
    with pytest.raises(TopologyBuildError):
        build_small_world(5, k=6, p=0.2, seed=1)


def test_relabel_rejects_a_disconnected_graph() -> None:
    # Defense-in-depth: every generated topology passes through this single
    # choke point, so any disconnected graph -- regardless of which
    # topology kind produced it -- must be rejected here too.
    disconnected = nx.Graph()
    disconnected.add_nodes_from(range(4))
    disconnected.add_edge(0, 1)
    disconnected.add_edge(2, 3)  # two separate components
    with pytest.raises(TopologyBuildError, match="not connected"):
        _relabel_with_canonical_ids(disconnected)


def test_nodes_have_display_labels() -> None:
    g = build_complete(3)
    assert g.nodes["a1"]["display_label"] == "$a_1$"
    assert g.nodes["a2"]["display_label"] == "$a_2$"


def test_build_topology_dispatch() -> None:
    assert set(build_topology("complete", 4).nodes) == {"a1", "a2", "a3", "a4"}
    assert build_topology("ring", 4).number_of_edges() == 4
    assert build_topology("small_world", 10, k=4, p=0.2, seed=1).number_of_nodes() == 10


def test_build_topology_unknown_name_raises() -> None:
    with pytest.raises(TopologyBuildError):
        build_topology("not_a_topology", 4)


def test_graph_basename_no_topology() -> None:
    assert graph_basename("complete", 10) == "complete__n010"
    assert graph_basename("ring", 10) == "ring__n010"


def test_graph_basename_small_world_includes_params() -> None:
    assert (
        graph_basename("small_world", 10, k=4, p=0.2, seed=42)
        == "small_world__n010__seed42__k4__p0.2"
    )
