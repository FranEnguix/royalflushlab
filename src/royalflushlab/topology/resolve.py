"""Resolves a concrete experiment's ``TopologyConfig`` to an ``nx.Graph`` at run time."""

from __future__ import annotations

from pathlib import Path

import networkx as nx

from royalflushlab.config.schemas.topology import TopologyConfig
from royalflushlab.randomness import topology_per_run_seed
from royalflushlab.topology.custom import load_custom_graph
from royalflushlab.topology.generate import resolve_generated_graph
from royalflushlab.topology.graph_report import write_graph_properties_report


def resolve_topology_graph(
    topology: TopologyConfig, *, num_agents: int, run_seed: int, graphs_dir: Path
) -> nx.Graph:
    if topology.source == "custom":
        assert topology.path is not None
        path = Path(topology.path)
        graph = load_custom_graph(path, expected_num_agents=num_agents)
        # Custom topologies have no GML/PDF/HTML rendering path of their own
        # (unlike generated ones, which get a report from
        # resolve_generated_graph itself) -- the source GML's own stem is
        # the closest equivalent to "the same filename as the graph files".
        write_graph_properties_report(graph, basename=path.stem, output_dir=graphs_dir)
        return graph

    assert topology.name is not None
    seed = topology.seed
    if topology.seed_policy == "per_run" and seed is not None:
        seed = topology_per_run_seed(run_seed, seed)

    # resolve_generated_graph already writes the matching .tex report
    # alongside the .gml/.pdf/.html files it produces (or reuses).
    return resolve_generated_graph(
        topology=topology.name,
        num_agents=num_agents,
        seed=seed,
        k=topology.k,
        p=topology.p,
        output_dir=graphs_dir,
    )
