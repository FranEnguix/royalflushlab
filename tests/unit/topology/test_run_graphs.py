from __future__ import annotations

from pathlib import Path

import networkx as nx

from royalflushlab.config.schemas.topology import TopologyConfig
from royalflushlab.topology.configured import build_run_graphs
from royalflushlab.topology.resolve import resolve_topology_graph

SMALL_WORLD = {"source": "generated", "name": "small_world", "k": 4, "p": 0.2, "seed": 42}
SEEDS = [42, 43, 44]


def _edges(graph: nx.Graph) -> set[frozenset[str]]:
    return {frozenset(edge) for edge in graph.edges}


def test_run_graphs_are_the_ones_the_runs_use(tmp_path: Path) -> None:
    topology = TopologyConfig.from_dict({**SMALL_WORLD, "seed_policy": "per_run"})
    graphs = build_run_graphs(topology, num_agents=20, run_seeds=SEEDS)

    used = [
        resolve_topology_graph(topology, num_agents=20, run_seed=seed, graphs_dir=tmp_path)
        for seed in SEEDS
    ]

    assert [_edges(g) for g in graphs] == [_edges(g) for g in used]
    assert len({frozenset(_edges(g)) for g in graphs}) == len(SEEDS)


def test_a_fixed_topology_has_one_graph() -> None:
    topology = TopologyConfig.from_dict({**SMALL_WORLD, "seed_policy": "fixed"})
    assert len(build_run_graphs(topology, num_agents=20, run_seeds=SEEDS)) == 1
