from __future__ import annotations

import pytest

from royalflushlab.config.errors import ConfigValidationError
from royalflushlab.registries.algorithms import (
    ALGORITHM_REGISTRY,
    ALL_BUDGETS,
    NON_COMMUNICATING_BUDGETS,
    get_algorithm_info,
)

SACOAL_KAPPA = {"sim_sacoal_kappa", "dis_sacoal_kappa"}
SACOAL_TAU = {"sim_sacoal_tau", "dis_sacoal_tau"}
SACOWAL_KAPPA = {"sim_sacowal_kappa", "dis_sacowal_kappa"}
SACOWAL_TAU = {"sim_sacowal_tau", "dis_sacowal_tau"}
SACOAL_FAMILY = SACOAL_KAPPA | SACOAL_TAU
SACOWAL_FAMILY = SACOWAL_KAPPA | SACOWAL_TAU
COALITION_FAMILY = SACOAL_FAMILY | SACOWAL_FAMILY

ALL_ALGORITHMS = {
    "local",
    "centralized",
    "fedavg",
    "fedprox",
    "col",
    "cowl",
    "acol",
    "acowl",
    "swans",
} | COALITION_FAMILY


def test_all_algorithms_registered() -> None:
    assert set(ALGORITHM_REGISTRY) == ALL_ALGORITHMS


@pytest.mark.parametrize("key", ["local", "centralized"])
def test_local_and_centralized_ignore_communication_budgets(key: str) -> None:
    info = get_algorithm_info(key)
    assert info.applicable_budgets == NON_COMMUNICATING_BUDGETS
    assert info.requires_topology is False


@pytest.mark.parametrize(
    "key",
    ["fedavg", "fedprox", "col", "cowl", "acol", "acowl", "swans", *sorted(COALITION_FAMILY)],
)
def test_communicating_algorithms_use_all_four_budgets(key: str) -> None:
    assert get_algorithm_info(key).applicable_budgets == ALL_BUDGETS


@pytest.mark.parametrize(
    "key", ["col", "cowl", "acol", "acowl", "swans", *sorted(COALITION_FAMILY)]
)
def test_dfl_algorithms_require_topology(key: str) -> None:
    assert get_algorithm_info(key).requires_topology is True


@pytest.mark.parametrize("key", ["local", "centralized", "fedavg", "fedprox"])
def test_reference_and_cfl_algorithms_do_not_require_topology(key: str) -> None:
    assert get_algorithm_info(key).requires_topology is False


@pytest.mark.parametrize("key", ["col", "acol", *sorted(SACOAL_FAMILY)])
def test_epsilon_family_has_consensus_step_warmup(key: str) -> None:
    assert get_algorithm_info(key).has_consensus_step_warmup is True


@pytest.mark.parametrize("key", ["cowl", "acowl", "swans", *sorted(SACOWAL_FAMILY)])
def test_mh_family_has_no_consensus_step_warmup(key: str) -> None:
    assert get_algorithm_info(key).has_consensus_step_warmup is False


def test_fedprox_requires_mu() -> None:
    info = get_algorithm_info("fedprox")
    with pytest.raises(ConfigValidationError, match="requires"):
        info.validate_params({})
    info.validate_params({"mu": 0.1})


def test_fedprox_rejects_unknown_param() -> None:
    info = get_algorithm_info("fedprox")
    with pytest.raises(ConfigValidationError, match="does not accept"):
        info.validate_params({"mu": 0.1, "kappa": 0.5})


@pytest.mark.parametrize("key", sorted(SACOAL_KAPPA | SACOWAL_KAPPA))
def test_kappa_variants_require_kappa_not_tau(key: str) -> None:
    info = get_algorithm_info(key)
    base_params = {
        "consensus_iterations": 10,
        "bootstrap_epochs": 1,
        "similarity_function": "cosine",
        "intra_coalition_probability": 0.8,
        "tau": 0.5,
    }
    if info.has_consensus_step_warmup:
        base_params["consensus_step_warmup_iterations"] = 5
    with pytest.raises(ConfigValidationError):
        info.validate_params(base_params)


@pytest.mark.parametrize("key", sorted(SACOWAL_FAMILY))
def test_sacowal_variants_have_no_warmup_param(key: str) -> None:
    info = get_algorithm_info(key)
    assert "consensus_step_warmup_iterations" not in info.required_params
    params = {
        "consensus_iterations": 10,
        "bootstrap_epochs": 1,
        "similarity_function": "cosine",
        "intra_coalition_probability": 0.8,
    }
    if key in SACOWAL_KAPPA:
        params["kappa"] = 0.3
    else:
        params["tau"] = 0.7
    info.validate_params(params)


@pytest.mark.parametrize("key", sorted(SACOAL_KAPPA | SACOWAL_KAPPA))
def test_kappa_out_of_range_rejected(key: str) -> None:
    info = get_algorithm_info(key)
    params = {
        "consensus_iterations": 10,
        "bootstrap_epochs": 1,
        "similarity_function": "cosine",
        "intra_coalition_probability": 0.8,
        "kappa": 0.0,
    }
    if info.has_consensus_step_warmup:
        params["consensus_step_warmup_iterations"] = 5
    with pytest.raises(ConfigValidationError):
        info.validate_params(params)


def test_unknown_algorithm_raises() -> None:
    with pytest.raises(ConfigValidationError):
        get_algorithm_info("not_an_algorithm")


def test_only_swans_may_end_without_its_communication_budgets() -> None:
    assert get_algorithm_info("swans").required_budgets == NON_COMMUNICATING_BUDGETS
    assert get_algorithm_info("acol").required_budgets == ALL_BUDGETS
    assert get_algorithm_info("local").required_budgets == NON_COMMUNICATING_BUDGETS
