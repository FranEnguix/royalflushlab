from __future__ import annotations

from typing import Any

import pytest

from royalflushlab.algorithms.sacowal_kappa import SacowalKappaAlgorithm


def _make(
    common_kwargs: dict[str, Any], ring_graph, *, eta: str = "sim", kappa: float = 0.5
) -> SacowalKappaAlgorithm:
    return SacowalKappaAlgorithm(
        graph=ring_graph,
        consensus_iterations=3,
        bootstrap_epochs=1,
        similarity_function="cosine",
        intra_coalition_probability=0.8,
        eta=eta,  # type: ignore[arg-type]
        kappa=kappa,
        **common_kwargs,
    )


def test_sacowal_kappa_all_agents_start_with_identical_parameters(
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
def test_sacowal_kappa_has_no_epsilon_state(
    common_kwargs: dict[str, Any], ring_graph, eta: str
) -> None:
    algo = _make(common_kwargs, ring_graph, eta=eta)
    assert not hasattr(algo, "epsilons")


@pytest.mark.parametrize("eta", ["sim", "dis"])
def test_sacowal_kappa_bootstrap_exchanges_degree_not_epsilon(
    common_kwargs: dict[str, Any], ring_graph, eta: str
) -> None:
    algo = _make(common_kwargs, ring_graph, eta=eta)
    init_result = algo.initialize()
    assert not any(m.type == "epsilon" for m in init_result.messages)
    assert any(m.type == "degree" for m in init_result.messages)
    assert not any(m.topic == "consensus_step_warmup" for m in init_result.messages)


@pytest.mark.parametrize("eta", ["sim", "dis"])
def test_sacowal_kappa_bootstrap_initializes_full_cache(
    common_kwargs: dict[str, Any], ring_graph, eta: str
) -> None:
    algo = _make(common_kwargs, ring_graph, eta=eta)
    algo.initialize()
    for agent_id in common_kwargs["agent_ids"]:
        assert set(algo.cache[agent_id]) == set(ring_graph.neighbors(agent_id))


@pytest.mark.parametrize("eta", ["sim", "dis"])
def test_sacowal_kappa_consensus_uses_mh_weight_not_epsilon(
    common_kwargs: dict[str, Any], ring_graph, eta: str
) -> None:
    algo = _make(common_kwargs, ring_graph, eta=eta)
    algo.initialize()
    agent_id = common_kwargs["agent_ids"][0]
    algo._do_training(agent_id)
    action = algo._do_consensus_interaction(agent_id)
    assert not any(m.type == "epsilon" for m in action.messages)
    assert all(m.type == algo.model_type for m in action.messages)


@pytest.mark.parametrize("eta", ["sim", "dis"])
def test_sacowal_kappa_one_includes_every_neighbor_regardless_of_orientation(
    common_kwargs: dict[str, Any], ring_graph, eta: str
) -> None:
    algo = _make(common_kwargs, ring_graph, eta=eta, kappa=1.0)
    algo.initialize()
    agent_id = common_kwargs["agent_ids"][0]
    algo._do_training(agent_id)
    intra, out = algo._coalitions[agent_id]
    assert set(intra) == set(ring_graph.neighbors(agent_id))
    assert out == []


def test_sacowal_kappa_dis_prioritizes_least_compatible_neighbors(
    common_kwargs: dict[str, Any], ring_graph
) -> None:
    algo = _make(common_kwargs, ring_graph, eta="dis", kappa=0.5)
    algo.initialize()
    agent_id = common_kwargs["agent_ids"][0]
    neighbors = list(ring_graph.neighbors(agent_id))
    algo.cache[agent_id] = dict(zip(neighbors, [0.9, 0.1], strict=True))
    algo._do_training(agent_id)
    intra, out = algo._coalitions[agent_id]
    assert intra == [neighbors[1]]  # lowest sigma (0.1) wins under Dis
    assert out == [neighbors[0]]
