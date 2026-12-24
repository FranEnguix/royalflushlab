"""Warnings about valid experiments that would not compare algorithms fairly.

``rfl expand`` shows them. None makes an experiment invalid: a study may do
these things on purpose.
"""

from __future__ import annotations

import json
from collections import defaultdict

import networkx as nx

from royalflushlab.config.schemas.experiment import ConcreteExperiment
from royalflushlab.registries.algorithms import display_name_for_algorithm, get_algorithm_info
from royalflushlab.topology.configured import build_run_graphs

MATCH_TOLERANCE = 0.05
"""Largest relative gap in communication that still counts as matched."""


def model_messages_per_local_training(experiment: ConcreteExperiment, graph: nx.Graph) -> float:
    """Models sent, over all agents, for each local training that one agent does.

    A synchronous iteration sends one model each way over every connection, and
    a round has one local training per agent. An asynchronous iteration sends
    one model each way over a single connection.
    """
    iterations: int = experiment.algorithm.params["consensus_iterations"]
    if get_algorithm_info(experiment.algorithm.name).round_kind == "global":
        return 2 * iterations * int(graph.number_of_edges()) / experiment.num_agents
    return 2 * iterations


def oscillates(graph: nx.Graph) -> bool:
    """Whether CoL's step size, one over the largest degree, never settles.

    It happens exactly when every agent has the same number of neighbors and
    the graph is bipartite, such as a ring with an even number of agents.
    """
    return bool(nx.is_regular(graph) and nx.is_bipartite(graph))


def _describe(experiment: ConcreteExperiment) -> str:
    topology = experiment.topology
    assert topology is not None
    return (
        f"{experiment.workload.dataset.name}, n={experiment.num_agents}, "
        f"topology={topology.name or topology.path}"
    )


def fairness_warnings(experiments: list[ConcreteExperiment]) -> list[str]:
    """One line per problem, each reported once however many experiments share it."""
    warnings: dict[str, None] = {}
    groups: dict[str, list[tuple[ConcreteExperiment, float]]] = defaultdict(list)
    for experiment in experiments:
        if experiment.topology is None:
            continue
        graphs = build_run_graphs(
            experiment.topology,
            num_agents=experiment.num_agents,
            run_seeds=experiment.runtime.seeds(),
        )
        if experiment.algorithm.name == "col" and any(oscillates(g) for g in graphs):
            warnings[
                f"CoL never converges on this network ({_describe(experiment)}): every agent has "
                "the same number of neighbors and the network is bipartite, so models oscillate."
            ] = None
        key = json.dumps(
            [
                experiment.workload.to_dict(),
                experiment.num_agents,
                experiment.training.to_dict(),
                experiment.budgets.to_dict(),
                experiment.topology.to_dict(),
            ],
            sort_keys=True,
        )
        # Every graph of one topology definition has the same number of connections.
        rate = model_messages_per_local_training(experiment, graphs[0])
        groups[key].append((experiment, rate))

    for members in groups.values():
        rates: dict[float, set[str]] = defaultdict(set)
        for experiment, rate in members:
            rates[round(rate, 3)].add(display_name_for_algorithm(experiment.algorithm.name))
        if max(rates) <= min(rates) * (1 + MATCH_TOLERANCE):
            continue
        listed = "; ".join(f"{', '.join(sorted(rates[rate]))}: {rate:g}" for rate in sorted(rates))
        warnings[
            f"Communication is not matched ({_describe(members[0][0])}). Models sent per local "
            f"training: {listed}. To match, set the asynchronous consensus_iterations to the "
            "synchronous value * num_edges // num_agents."
        ] = None
    return list(warnings)
