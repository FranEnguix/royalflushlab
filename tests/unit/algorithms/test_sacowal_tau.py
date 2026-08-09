from __future__ import annotations

from typing import Any

import pytest

from royalflushlab.algorithms.sacowal_tau import SacowalTauAlgorithm


def _make(
    common_kwargs: dict[str, Any], ring_graph, *, eta: str = "sim", tau: float = 0.0
) -> SacowalTauAlgorithm:
    return SacowalTauAlgorithm(
        graph=ring_graph,
        consensus_iterations=3,
        bootstrap_epochs=1,
        similarity_function="cosine",
        intra_coalition_probability=0.8,
        eta=eta,  # type: ignore[arg-type]
        tau=tau,
        **common_kwargs,
    )


def test_sacowal_tau_all_agents_start_with_identical_parameters(
    common_kwargs: dict[str, Any], ring_graph
) -> None:
    # SACowaL forms coalitions by comparing raw parameters directly, so a
    # difference in initial weights would bias coalition formation toward
    # incidental initialization similarity rather than genuine semantic
    # compatibility.
    algo = _make(common_kwargs, ring_graph)
    agent_ids = common_kwargs["agent_ids"]
    reference = list(algo.models[agent_ids[0]].state_dict().values())
    for agent_id in agent_ids[1:]:
        other = list(algo.models[agent_id].state_dict().values())
        for ref_tensor, other_tensor in zip(reference, other, strict=True):
            assert (ref_tensor == other_tensor).all()


@pytest.mark.parametrize("eta", ["sim", "dis"])
def test_sacowal_tau_has_no_epsilon_state(
    common_kwargs: dict[str, Any], ring_graph, eta: str
) -> None:
    algo = _make(common_kwargs, ring_graph, eta=eta)
    assert not hasattr(algo, "epsilons")


@pytest.mark.parametrize("eta", ["sim", "dis"])
def test_sacowal_tau_zero_includes_every_neighbor(
    common_kwargs: dict[str, Any], ring_graph, eta: str
) -> None:
    algo = _make(common_kwargs, ring_graph, eta=eta, tau=0.0)
    algo.initialize()
    agent_id = common_kwargs["agent_ids"][0]
    algo._do_training(agent_id)
    intra, out = algo._coalitions[agent_id]
    assert set(intra) == set(ring_graph.neighbors(agent_id))
    assert out == []


@pytest.mark.parametrize("eta", ["sim", "dis"])
def test_sacowal_tau_local_round_completion(
    common_kwargs: dict[str, Any], ring_graph, eta: str
) -> None:
    algo = _make(common_kwargs, ring_graph, eta=eta, tau=0.0)
    algo.initialize()
    agent_id = common_kwargs["agent_ids"][0]
    algo._do_training(agent_id)
    last_action = None
    for _ in range(algo.consensus_iterations):
        last_action = algo._do_consensus_interaction(agent_id)
    assert last_action is not None
    assert last_action.completed_local_round_agent == agent_id


def test_sacowal_tau_dis_includes_neighbors_with_sigma_leq_one_minus_tau(
    common_kwargs: dict[str, Any], ring_graph
) -> None:
    algo = _make(common_kwargs, ring_graph, eta="dis", tau=0.7)
    algo.initialize()
    agent_id = common_kwargs["agent_ids"][0]
    neighbors = list(ring_graph.neighbors(agent_id))
    algo.cache[agent_id] = dict(zip(neighbors, [0.35, 0.25], strict=True))
    algo._do_training(agent_id)
    intra, out = algo._coalitions[agent_id]
    assert set(intra) == {neighbors[1]}  # 0.25 <= 1 - 0.7 == 0.3
    assert set(out) == {neighbors[0]}  # 0.35 > 0.3
