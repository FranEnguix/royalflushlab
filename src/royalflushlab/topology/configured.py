"""Builds the graph that a topology definition describes, without writing files."""

from __future__ import annotations

from pathlib import Path

import networkx as nx

from royalflushlab.config.schemas.topology import TopologyConfig
from royalflushlab.topology.build import build_topology
from royalflushlab.topology.custom import load_custom_graph


def build_configured_graph(topology: TopologyConfig, *, num_agents: int) -> nx.Graph:
    """For ``seed_policy: per_run`` this is the graph of the configured seed, one of many."""
    if topology.source == "custom":
        assert topology.path is not None
        return load_custom_graph(Path(topology.path), expected_num_agents=num_agents)
    assert topology.name is not None
    return build_topology(topology.name, num_agents, k=topology.k, p=topology.p, seed=topology.seed)
