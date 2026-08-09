from __future__ import annotations

from typing import Any

import pytest

from royalflushlab.algorithms.sacoal_tau import SacoalTauAlgorithm


def _make(
    common_kwargs: dict[str, Any], ring_graph, *, eta: str = "sim", tau: float = 0.0
) -> SacoalTauAlgorithm:
    return SacoalTauAlgorithm(
        graph=ring_graph,
        consensus_iterations=3,
        consensus_step_warmup_iterations=2,
        bootstrap_epochs=1,
        similarity_function="cosine",
        intra_coalition_probability=0.8,
        eta=eta,  # type: ignore[arg-type]
        tau=tau,
        **common_kwargs,
    )


def test_sacoal_tau_all_agents_start_with_identical_parameters(
    common_kwargs: dict[str, Any], ring_graph
) -> None:
    # SACoaL forms coalitions by comparing raw parameters directly, so a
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
def test_sacoal_tau_zero_includes_every_neighbor_in_coalition(
    common_kwargs: dict[str, Any], ring_graph, eta: str
) -> None:
    # q >= 0 always holds for both orientations (sigma in [0,1], so does
    # 1 - sigma), so tau=0 is the same "include everyone" endpoint either way.
    algo = _make(common_kwargs, ring_graph, eta=eta, tau=0.0)
    algo.initialize()
    agent_id = common_kwargs["agent_ids"][0]
    algo._do_training(agent_id)
    intra, out = algo._coalitions[agent_id]
    assert set(intra) == set(ring_graph.neighbors(agent_id))
    assert out == []


@pytest.mark.parametrize("eta", ["sim", "dis"])
def test_sacoal_tau_one_excludes_non_maximal_neighbors(
    common_kwargs: dict[str, Any], ring_graph, eta: str
) -> None:
    # Random init model states essentially never score exactly 1.0
    # compatibility, so q_eta(j) >= 1.0 is never satisfied under either
    # orientation.
    algo = _make(common_kwargs, ring_graph, eta=eta, tau=1.0)
    algo.initialize()
    agent_id = common_kwargs["agent_ids"][0]
    algo._do_training(agent_id)
    intra, out = algo._coalitions[agent_id]
    assert intra == []
    assert set(out) == set(ring_graph.neighbors(agent_id))


@pytest.mark.parametrize("eta", ["sim", "dis"])
def test_sacoal_tau_has_consensus_step_warmup(
    common_kwargs: dict[str, Any], ring_graph, eta: str
) -> None:
    algo = _make(common_kwargs, ring_graph, eta=eta)
    init_result = algo.initialize()
    assert any(m.topic == "consensus_step_warmup" for m in init_result.messages)


def test_sacoal_tau_sim_includes_neighbors_with_sigma_geq_tau(
    common_kwargs: dict[str, Any], ring_graph
) -> None:
    algo = _make(common_kwargs, ring_graph, eta="sim", tau=0.7)
    algo.initialize()
    agent_id = common_kwargs["agent_ids"][0]
    neighbors = list(ring_graph.neighbors(agent_id))
    algo.cache[agent_id] = dict(zip(neighbors, [0.8, 0.6], strict=True))
    algo._do_training(agent_id)
    intra, out = algo._coalitions[agent_id]
    assert set(intra) == {neighbors[0]}  # 0.8 >= 0.7
    assert set(out) == {neighbors[1]}  # 0.6 < 0.7


def test_sacoal_tau_dis_includes_neighbors_with_sigma_leq_one_minus_tau(
    common_kwargs: dict[str, Any], ring_graph
) -> None:
    algo = _make(common_kwargs, ring_graph, eta="dis", tau=0.7)
    algo.initialize()
    agent_id = common_kwargs["agent_ids"][0]
    neighbors = list(ring_graph.neighbors(agent_id))
    # threshold is sigma <= 1 - 0.7 == 0.3
    algo.cache[agent_id] = dict(zip(neighbors, [0.35, 0.25], strict=True))
    algo._do_training(agent_id)
    intra, out = algo._coalitions[agent_id]
    assert set(intra) == {neighbors[1]}  # 0.25 <= 0.3
    assert set(out) == {neighbors[0]}  # 0.35 > 0.3
