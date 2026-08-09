from __future__ import annotations

import networkx as nx

from royalflushlab.algorithms.consensus_step import (
    initial_epsilon,
    pairwise_epsilon_update,
    synchronous_epsilon_sweep,
)


def test_initial_epsilon_is_inverse_degree() -> None:
    assert initial_epsilon(4) == 0.25
    assert initial_epsilon(1) == 1.0


def test_pairwise_epsilon_update_is_the_min() -> None:
    assert pairwise_epsilon_update(0.5, 0.25) == 0.25
    assert pairwise_epsilon_update(0.1, 0.9) == 0.1


def test_synchronous_sweep_converges_to_inverse_max_degree_on_ring() -> None:
    # Ring: every node has degree 2, so already at 1/2 after initialization.
    graph = nx.cycle_graph(5)
    graph = nx.relabel_nodes(graph, {i: f"a{i + 1}" for i in graph.nodes})
    epsilons = {node: initial_epsilon(graph.degree[node]) for node in graph.nodes}
    for _ in range(graph.number_of_nodes()):  # diameter-many sweeps is enough
        epsilons = synchronous_epsilon_sweep(epsilons, graph)
    assert all(v == 0.5 for v in epsilons.values())


def test_synchronous_sweep_converges_to_inverse_max_degree_on_star() -> None:
    # Star with center degree 4, leaves degree 1: converged value = 1/4 everywhere.
    graph = nx.star_graph(4)  # center=0, leaves 1..4
    graph = nx.relabel_nodes(graph, {i: f"a{i + 1}" for i in graph.nodes})
    epsilons = {node: initial_epsilon(graph.degree[node]) for node in graph.nodes}
    diameter = nx.diameter(graph)
    for _ in range(diameter):
        epsilons = synchronous_epsilon_sweep(epsilons, graph)
    assert all(abs(v - 0.25) < 1e-12 for v in epsilons.values())


def test_synchronous_sweep_uses_simultaneous_old_values() -> None:
    # Path a1-a2-a3: degrees 1,2,1 -> initial eps 1,0.5,1.
    # One sweep must use the PRE-sweep values for all agents at once.
    graph = nx.path_graph(3)
    graph = nx.relabel_nodes(graph, {0: "a1", 1: "a2", 2: "a3"})
    epsilons = {"a1": 1.0, "a2": 0.5, "a3": 1.0}
    updated = synchronous_epsilon_sweep(epsilons, graph)
    # a1's only neighbor is a2 (old value 0.5) -> min(1.0, 0.5) = 0.5
    assert updated["a1"] == 0.5
    # a2's neighbors are a1, a3 (old values 1.0, 1.0) -> min(0.5, 1.0, 1.0) = 0.5
    assert updated["a2"] == 0.5
    assert updated["a3"] == 0.5
