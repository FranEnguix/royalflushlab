from __future__ import annotations

from typing import Any

import pytest

from royalflushlab.algorithms.sacoal_kappa import SacoalKappaAlgorithm


def _make(
    common_kwargs: dict[str, Any], ring_graph, *, eta: str = "sim", kappa: float = 0.5
) -> SacoalKappaAlgorithm:
    return SacoalKappaAlgorithm(
        graph=ring_graph,
        consensus_iterations=3,
        consensus_step_warmup_iterations=2,
        bootstrap_epochs=1,
        similarity_function="cosine",
        intra_coalition_probability=0.8,
        eta=eta,  # type: ignore[arg-type]
        kappa=kappa,
        **common_kwargs,
    )


def test_sacoal_kappa_all_agents_start_with_identical_parameters(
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
def test_sacoal_kappa_bootstrap_initializes_full_cache(
    common_kwargs: dict[str, Any], ring_graph, eta: str
) -> None:
    algo = _make(common_kwargs, ring_graph, eta=eta)
    algo.initialize()
    for agent_id in common_kwargs["agent_ids"]:
        neighbors = set(ring_graph.neighbors(agent_id))
        assert set(algo.cache[agent_id]) == neighbors
        for score in algo.cache[agent_id].values():
            assert 0.0 <= score <= 1.0


@pytest.mark.parametrize("eta", ["sim", "dis"])
def test_sacoal_kappa_bootstrap_messages_include_model_and_epsilon(
    common_kwargs: dict[str, Any], ring_graph, eta: str
) -> None:
    algo = _make(common_kwargs, ring_graph, eta=eta)
    init_result = algo.initialize()
    topics = {m.topic for m in init_result.messages}
    assert "consensus_step_warmup" in topics
    assert "semantic_bootstrap" in topics
    bootstrap_messages = [m for m in init_result.messages if m.topic == "semantic_bootstrap"]
    assert any(m.type == algo.model_type for m in bootstrap_messages)
    assert any(m.type == "epsilon" for m in bootstrap_messages)


@pytest.mark.parametrize("eta", ["sim", "dis"])
def test_sacoal_kappa_coalition_recomputed_each_round(
    common_kwargs: dict[str, Any], ring_graph, eta: str
) -> None:
    algo = _make(common_kwargs, ring_graph, eta=eta)
    algo.initialize()
    agent_id = common_kwargs["agent_ids"][0]
    algo._do_training(agent_id)
    intra, out = algo._coalitions[agent_id]
    neighbors = list(ring_graph.neighbors(agent_id))
    assert set(intra) | set(out) == set(neighbors)
    assert set(intra) & set(out) == set()


@pytest.mark.parametrize("eta", ["sim", "dis"])
def test_sacoal_kappa_cache_refreshed_only_for_contacted_pair(
    common_kwargs: dict[str, Any], ring_graph, eta: str
) -> None:
    algo = _make(common_kwargs, ring_graph, eta=eta)
    algo.initialize()
    agent_id = common_kwargs["agent_ids"][0]
    algo._do_training(agent_id)
    cache_before = {a: dict(algo.cache[a]) for a in common_kwargs["agent_ids"]}
    action = algo._do_consensus_interaction(agent_id)
    partner = next(m.recipient for m in action.messages if m.sender == agent_id)
    for a in common_kwargs["agent_ids"]:
        for neighbor, score in algo.cache[a].items():
            if {a, neighbor} == {agent_id, partner}:
                continue  # this pair is allowed to change
            assert cache_before[a][neighbor] == score


@pytest.mark.parametrize("eta", ["sim", "dis"])
def test_sacoal_kappa_local_round_completion_triggers_whole_system_evaluation(
    common_kwargs: dict[str, Any], ring_graph, eta: str
) -> None:
    algo = _make(common_kwargs, ring_graph, eta=eta)
    algo.initialize()
    agent_id = common_kwargs["agent_ids"][0]
    algo._do_training(agent_id)
    last_action = None
    for _ in range(algo.consensus_iterations):
        last_action = algo._do_consensus_interaction(agent_id)
    assert last_action is not None
    assert last_action.completed_local_round_agent == agent_id
    assert set(last_action.evaluation_agent_ids) == set(common_kwargs["agent_ids"])


@pytest.mark.parametrize("eta", ["sim", "dis"])
def test_sacoal_kappa_one_includes_every_neighbor_regardless_of_orientation(
    common_kwargs: dict[str, Any], ring_graph, eta: str
) -> None:
    algo = _make(common_kwargs, ring_graph, eta=eta, kappa=1.0)
    algo.initialize()
    agent_id = common_kwargs["agent_ids"][0]
    algo._do_training(agent_id)
    intra, out = algo._coalitions[agent_id]
    assert set(intra) == set(ring_graph.neighbors(agent_id))
    assert out == []


def test_sacoal_kappa_sim_prioritizes_most_compatible_neighbors(
    common_kwargs: dict[str, Any], ring_graph
) -> None:
    algo = _make(common_kwargs, ring_graph, eta="sim", kappa=0.5)
    algo.initialize()
    agent_id = common_kwargs["agent_ids"][0]
    neighbors = list(ring_graph.neighbors(agent_id))
    algo.cache[agent_id] = dict(zip(neighbors, [0.9, 0.1], strict=True))
    algo._do_training(agent_id)
    intra, out = algo._coalitions[agent_id]
    assert intra == [neighbors[0]]  # highest sigma (0.9) wins under Sim
    assert out == [neighbors[1]]


def test_sacoal_kappa_dis_prioritizes_least_compatible_neighbors(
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
