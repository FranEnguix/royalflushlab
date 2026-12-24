from __future__ import annotations

from typing import Any

import networkx as nx
import pytest
import torch

from royalflushlab.algorithms.compatibility import compatibility_score
from royalflushlab.algorithms.param_ops import flatten_parameters
from royalflushlab.algorithms.sacoal_kappa import SacoalKappaAlgorithm
from royalflushlab.algorithms.sacoal_tau import SacoalTauAlgorithm
from royalflushlab.algorithms.sacowal_kappa import SacowalKappaAlgorithm
from royalflushlab.algorithms.sacowal_tau import SacowalTauAlgorithm
from royalflushlab.config.errors import ConfigValidationError
from royalflushlab.registries.algorithms import ALGORITHM_FAMILIES, get_algorithm_info

EPSILON = {"consensus_step_warmup_iterations": 2}
VARIANTS: list[tuple[type, dict[str, Any]]] = [
    (SacoalKappaAlgorithm, {**EPSILON, "kappa": 0.5}),
    (SacoalTauAlgorithm, {**EPSILON, "tau": 0.8}),
    (SacowalKappaAlgorithm, {"kappa": 0.5}),
    (SacowalTauAlgorithm, {"tau": 0.8}),
]


@pytest.fixture
def coalition_common(common_kwargs: dict[str, Any], ring_graph: nx.Graph) -> dict[str, Any]:
    return {**common_kwargs, "graph": ring_graph}


def _build(cls: type, own: dict[str, Any], common: dict[str, Any], **extra: Any) -> Any:
    return cls(
        **common,
        consensus_iterations=2,
        bootstrap_epochs=1,
        similarity_function="cosine",
        intra_coalition_probability=0.8,
        eta="sim",
        **own,
        **extra,
    )


@pytest.mark.parametrize(("cls", "own"), VARIANTS)
def test_initial_training_compares_changes_once(
    cls: type, own: dict[str, Any], coalition_common: dict[str, Any]
) -> None:
    algorithm = _build(cls, own, coalition_common, similarity_basis="initial_training")
    start = {a: flatten_parameters(m).clone() for a, m in algorithm.models.items()}

    algorithm.initialize()

    change = {a: flatten_parameters(m) - start[a] for a, m in algorithm.models.items()}
    first = {a: dict(scores) for a, scores in algorithm.cache.items()}
    for agent, scores in first.items():
        assert set(scores) == set(algorithm.graph.neighbors(agent))
        for neighbor, score in scores.items():
            expected = compatibility_score("cosine", change[agent], change[neighbor])
            assert score == pytest.approx(expected)

    for _ in range(30):
        algorithm.run_next_action()
    assert algorithm.cache == first


@pytest.mark.parametrize(("cls", "own"), VARIANTS)
def test_model_basis_is_the_default_and_refreshes_scores(
    cls: type, own: dict[str, Any], coalition_common: dict[str, Any]
) -> None:
    default = _build(cls, own, coalition_common)
    explicit = _build(cls, own, coalition_common, similarity_basis="model")
    default.initialize()
    explicit.initialize()
    first = {a: dict(scores) for a, scores in default.cache.items()}

    for _ in range(30):
        default.run_next_action()
        explicit.run_next_action()

    assert default.cache == explicit.cache
    assert default.cache != first
    for agent, model in default.models.items():
        assert torch.equal(flatten_parameters(model), flatten_parameters(explicit.models[agent]))


@pytest.mark.parametrize(("cls", "own"), VARIANTS)
def test_both_bases_send_the_same_messages_at_the_start(
    cls: type, own: dict[str, Any], coalition_common: dict[str, Any]
) -> None:
    original = _build(cls, own, coalition_common).initialize()
    changed = _build(cls, own, coalition_common, similarity_basis="initial_training").initialize()
    assert original.messages == changed.messages
    assert original.training_samples == changed.training_samples


@pytest.mark.parametrize("name", [*ALGORITHM_FAMILIES["sacoal"], *ALGORITHM_FAMILIES["sacowal"]])
def test_basis_is_an_optional_validated_parameter(name: str) -> None:
    info = get_algorithm_info(name)
    params: dict[str, Any] = {
        "consensus_iterations": 2,
        "bootstrap_epochs": 1,
        "similarity_function": "cosine",
        "intra_coalition_probability": 0.8,
        name.rsplit("_", 1)[1]: 0.5,
    }
    if info.has_consensus_step_warmup:
        params["consensus_step_warmup_iterations"] = 2
    info.validate_params(params)
    info.validate_params({**params, "similarity_basis": "initial_training"})
    with pytest.raises(ConfigValidationError, match="similarity_basis"):
        info.validate_params({**params, "similarity_basis": "weights"})
