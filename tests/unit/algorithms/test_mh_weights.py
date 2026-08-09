from __future__ import annotations

import networkx as nx
import pytest

from royalflushlab.algorithms.mh_weights import mh_edge_weight, mh_synchronous_weights


def test_mh_edge_weight_formula() -> None:
    assert mh_edge_weight(3, 5) == pytest.approx(1 / 6)
    assert mh_edge_weight(5, 3) == pytest.approx(1 / 6)  # symmetric


def test_mh_synchronous_weights_symmetric() -> None:
    graph = nx.path_graph(3)
    graph = nx.relabel_nodes(graph, {0: "a1", 1: "a2", 2: "a3"})
    degrees = {node: graph.degree[node] for node in graph.nodes}
    weights = mh_synchronous_weights(graph, degrees)
    assert weights["a1"]["a2"] == pytest.approx(weights["a2"]["a1"])
    assert weights["a2"]["a3"] == pytest.approx(weights["a3"]["a2"])


def test_mh_synchronous_weights_nonnegative_diagonal() -> None:
    graph = nx.star_graph(4)
    graph = nx.relabel_nodes(graph, {i: f"a{i + 1}" for i in graph.nodes})
    degrees = {node: graph.degree[node] for node in graph.nodes}
    weights = mh_synchronous_weights(graph, degrees)
    for node in graph.nodes:
        assert weights[node][node] >= 0.0


def test_mh_synchronous_weights_rows_sum_to_one() -> None:
    graph = nx.cycle_graph(5)
    graph = nx.relabel_nodes(graph, {i: f"a{i + 1}" for i in graph.nodes})
    degrees = {node: graph.degree[node] for node in graph.nodes}
    weights = mh_synchronous_weights(graph, degrees)
    for node in graph.nodes:
        assert sum(weights[node].values()) == pytest.approx(1.0)


def test_mh_synchronous_weights_columns_sum_to_one_doubly_stochastic() -> None:
    graph = nx.erdos_renyi_graph(6, 0.6, seed=1)
    if not nx.is_connected(graph):
        graph = nx.path_graph(6)
    graph = nx.relabel_nodes(graph, {i: f"a{i + 1}" for i in graph.nodes})
    degrees = {node: graph.degree[node] for node in graph.nodes}
    weights = mh_synchronous_weights(graph, degrees)
    nodes = list(graph.nodes)
    for j in nodes:
        column_sum = sum(weights[i].get(j, 0.0) for i in nodes)
        assert column_sum == pytest.approx(1.0)


def test_mh_average_preservation_on_synchronous_step() -> None:
    import torch

    from royalflushlab.algorithms.param_ops import weighted_sum

    graph = nx.cycle_graph(4)
    graph = nx.relabel_nodes(graph, {i: f"a{i + 1}" for i in graph.nodes})
    degrees = {node: graph.degree[node] for node in graph.nodes}
    weights = mh_synchronous_weights(graph, degrees)

    states = {
        "a1": {"w": torch.tensor([1.0])},
        "a2": {"w": torch.tensor([2.0])},
        "a3": {"w": torch.tensor([3.0])},
        "a4": {"w": torch.tensor([4.0])},
    }
    average_before = sum((s["w"] for s in states.values()), torch.zeros(1)) / 4

    updated = {}
    for node in graph.nodes:
        row = weights[node]
        neighbor_weights = {n: w for n, w in row.items() if n != node}
        updated[node] = weighted_sum(row[node], states[node], neighbor_weights, states)

    average_after = sum((s["w"] for s in updated.values()), torch.zeros(1)) / 4
    assert torch.allclose(average_before, average_after, atol=1e-6)
