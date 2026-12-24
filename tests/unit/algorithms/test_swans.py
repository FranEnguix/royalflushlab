from __future__ import annotations

from typing import Any

import networkx as nx
import pytest
import torch

from royalflushlab.algorithms.acol import AcolAlgorithm
from royalflushlab.algorithms.param_ops import flatten_state_dict
from royalflushlab.algorithms.swans import SwansAlgorithm
from royalflushlab.config.errors import ConfigValidationError
from royalflushlab.registries.algorithms import get_algorithm_info
from tests.unit.algorithms.conftest import make_training_config

ACOL_PARAMS: dict[str, Any] = {"consensus_iterations": 3, "consensus_step_warmup_iterations": 2}
VERY_SENSITIVE = 1e6


@pytest.fixture
def grouped_kwargs(common_kwargs: dict[str, Any], agent_ids: list[str]) -> dict[str, Any]:
    """Agents a1 and a2 hold the same inputs; a3 and a4 hold very different ones."""
    features, labels = common_kwargs["agent_train_data"]["a1"]
    data = {
        agent_id: (features + (10.0 if agent_id in ("a3", "a4") else 0.0), labels)
        for agent_id in agent_ids
    }
    return {**common_kwargs, "agent_train_data": data}


def _make(kwargs: dict[str, Any], graph: nx.Graph, **overrides: Any) -> SwansAlgorithm:
    params: dict[str, Any] = {
        **ACOL_PARAMS,
        "distance_sensitivity": VERY_SENSITIVE,
        "minimum_exchange_probability": 0.0,
        **overrides,
    }
    return SwansAlgorithm(graph=graph, **params, **kwargs)


def _exchanged_pairs(algorithm: SwansAlgorithm, actions: int) -> set[frozenset[str]]:
    return {
        frozenset((message.sender, message.recipient))
        for _ in range(actions)
        for message in algorithm.run_next_action().messages
    }


def test_neighbors_receive_one_fingerprint_before_training(
    grouped_kwargs: dict[str, Any], ring_graph: nx.Graph
) -> None:
    algorithm = _make(grouped_kwargs, ring_graph)
    result = algorithm.initialize()
    sent = [m for m in result.messages if m.type == "fingerprint"]
    assert {(m.sender, m.recipient) for m in sent} == {
        pair for a, b in ring_graph.edges for pair in ((a, b), (b, a))
    }
    assert len(sent) == 2 * ring_graph.number_of_edges()
    assert {m.num_bytes for m in sent} == {algorithm.fingerprint_bytes}
    assert result.training_samples == 0


def test_without_a_minimum_only_agents_with_similar_data_exchange(
    grouped_kwargs: dict[str, Any], ring_graph: nx.Graph
) -> None:
    algorithm = _make(grouped_kwargs, ring_graph)
    algorithm.initialize()
    assert _exchanged_pairs(algorithm, 200) == {frozenset(("a1", "a2")), frozenset(("a3", "a4"))}


def test_the_minimum_keeps_every_link_in_use(
    grouped_kwargs: dict[str, Any], ring_graph: nx.Graph
) -> None:
    algorithm = _make(grouped_kwargs, ring_graph, minimum_exchange_probability=0.2)
    algorithm.initialize()
    assert algorithm.exchange_probability("a1", "a2") == pytest.approx(1.0)
    assert algorithm.exchange_probability("a2", "a3") == pytest.approx(0.2)
    assert len(_exchanged_pairs(algorithm, 400)) == ring_graph.number_of_edges()


def test_exploration_lowers_the_minimum_over_the_first_rounds(
    grouped_kwargs: dict[str, Any], ring_graph: nx.Graph
) -> None:
    algorithm = _make(
        grouped_kwargs, ring_graph, minimum_exchange_probability=0.1, exploration_rounds=2
    )
    algorithm.initialize()
    probabilities = [algorithm.exchange_probability("a2", "a3")]
    while algorithm.round_tracker.local_round("a2") < 3:
        action = algorithm.run_next_action()
        if action.completed_local_round_agent == "a2":
            probabilities.append(algorithm.exchange_probability("a2", "a3"))
    assert probabilities == pytest.approx([1.0, 0.5, 0.1, 0.1])


def test_skipped_interactions_still_complete_the_round(
    grouped_kwargs: dict[str, Any], agent_ids: list[str]
) -> None:
    split = nx.Graph([("a1", "a3"), ("a2", "a4")])
    algorithm = _make(grouped_kwargs, split)
    algorithm.initialize()
    actions = [algorithm.run_next_action() for _ in range(60)]
    assert not any(action.messages for action in actions)
    assert {a.completed_local_round_agent for a in actions} >= set(agent_ids)


def test_is_acol_when_all_data_look_alike(
    common_kwargs: dict[str, Any], agent_ids: list[str], ring_graph: nx.Graph
) -> None:
    same = common_kwargs["agent_train_data"]["a1"]
    kwargs = {**common_kwargs, "agent_train_data": dict.fromkeys(agent_ids, same)}
    swans = _make(kwargs, ring_graph)
    acol = AcolAlgorithm(graph=ring_graph, **ACOL_PARAMS, **kwargs)
    swans.initialize()
    acol.initialize()
    for _ in range(30):
        assert swans.run_next_action() == acol.run_next_action()
    for agent_id in agent_ids:
        assert torch.equal(
            flatten_state_dict(swans.models[agent_id].state_dict()),
            flatten_state_dict(acol.models[agent_id].state_dict()),
        )


def test_rejects_different_starting_weights(
    common_kwargs: dict[str, Any], ring_graph: nx.Graph
) -> None:
    training = make_training_config(initial_weights="per_agent")
    with pytest.raises(ValueError, match="initial_weights: shared"):
        _make({**common_kwargs, "training_config": training}, ring_graph)


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("distance_sensitivity", 0),
        ("minimum_exchange_probability", 1.5),
        ("exploration_rounds", 0),
    ],
)
def test_invalid_parameters_are_rejected(name: str, value: float) -> None:
    params = {
        **ACOL_PARAMS,
        "distance_sensitivity": 100,
        "minimum_exchange_probability": 0.05,
        name: value,
    }
    with pytest.raises(ConfigValidationError, match=name):
        get_algorithm_info("swans").validate_params(params)
