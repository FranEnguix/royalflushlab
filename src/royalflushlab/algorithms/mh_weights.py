"""Metropolis-Hastings edge-weight construction (algorithms.tex, section "Metropolis-
Hastings consensus-weighted learning"). Shared by CowL, ACowL, SACowaL-kappa, SACowaL-tau.
"""

from __future__ import annotations

from collections.abc import Mapping

import networkx as nx


def mh_edge_weight(degree_i: int, degree_j: int) -> float:
    return 1.0 / (1.0 + max(degree_i, degree_j))


def mh_synchronous_weights(
    graph: nx.Graph, degrees: Mapping[str, int]
) -> dict[str, dict[str, float]]:
    """Full synchronous MH weight matrix, keyed ``weights[i][j]`` including ``weights[i][i]``."""
    weights: dict[str, dict[str, float]] = {}
    for agent_id in graph.nodes:
        row: dict[str, float] = {}
        for neighbor_id in graph.neighbors(agent_id):
            row[neighbor_id] = mh_edge_weight(degrees[agent_id], degrees[neighbor_id])
        row[agent_id] = 1.0 - sum(row.values())
        weights[agent_id] = row
    return weights
