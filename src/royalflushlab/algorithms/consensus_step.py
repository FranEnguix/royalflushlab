"""Dynamic consensus-step (epsilon) initialization and warmup updates.

Shared by CoL, ACoL, SACoaL-kappa, and SACoaL-tau (algorithms.tex, section 2).
"""

from __future__ import annotations

from collections.abc import Mapping

import networkx as nx


def initial_epsilon(degree: int) -> float:
    if degree <= 0:
        raise ValueError("degree must be positive.")
    return 1.0 / degree


def synchronous_epsilon_sweep(epsilons: Mapping[str, float], graph: nx.Graph) -> dict[str, float]:
    """One CoL-style synchronous all-neighbor warmup sweep.

    Every agent's new estimate is the minimum of its own and all neighbors'
    *current* (pre-sweep) estimates, computed simultaneously so the result
    does not depend on any per-agent traversal order.
    """
    updated: dict[str, float] = {}
    for agent_id in graph.nodes:
        neighbor_values = [epsilons[n] for n in graph.neighbors(agent_id)]
        updated[agent_id] = min([epsilons[agent_id], *neighbor_values])
    return updated


def pairwise_epsilon_update(eps_i: float, eps_j: float) -> float:
    """ACoL/SACoaL-style pairwise warmup/consensus exchange: both converge to the min."""
    return min(eps_i, eps_j)
