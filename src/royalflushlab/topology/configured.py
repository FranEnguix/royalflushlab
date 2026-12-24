"""Builds the graph that a topology definition describes, without writing files."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import replace
from pathlib import Path

import networkx as nx

from royalflushlab.config.schemas.topology import TopologyConfig
from royalflushlab.randomness import topology_per_run_seed
from royalflushlab.topology.build import build_topology
from royalflushlab.topology.custom import load_custom_graph


def build_configured_graph(topology: TopologyConfig, *, num_agents: int) -> nx.Graph:
    """For ``seed_policy: per_run`` this is the graph of the configured seed, one of many."""
    if topology.source == "custom":
        assert topology.path is not None
        return load_custom_graph(Path(topology.path), expected_num_agents=num_agents)
    assert topology.name is not None
    return build_topology(topology.name, num_agents, k=topology.k, p=topology.p, seed=topology.seed)


def build_run_graphs(
    topology: TopologyConfig, *, num_agents: int, run_seeds: Iterable[int]
) -> list[nx.Graph]:
    """Every graph the runs will use: one per run seed for ``per_run``, else one in total."""
    if topology.seed_policy != "per_run" or topology.seed is None:
        return [build_configured_graph(topology, num_agents=num_agents)]
    return [
        build_configured_graph(
            replace(topology, seed=topology_per_run_seed(run_seed, topology.seed)),
            num_agents=num_agents,
        )
        for run_seed in run_seeds
    ]
