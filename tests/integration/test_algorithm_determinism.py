"""Golden determinism tests: the same tiny experiment and seed must produce
identical logical states, messages, metrics, and counters on repeated
executions (excluding physical timestamps and wall time, which these
algorithm drivers do not produce at all).
"""

from __future__ import annotations

from typing import Any

import networkx as nx
import pytest
import torch

from royalflushlab.algorithms.factory import ALGORITHM_CLASSES
from royalflushlab.config.schemas.training import TrainingConfig
from royalflushlab.config.schemas.workload import ModelConfig

AGENT_IDS = ["a1", "a2", "a3", "a4"]
MODEL_TYPE = "mlp4"
INPUT_SHAPE = (2,)
NUM_CLASSES = 2


def _training_config() -> TrainingConfig:
    return TrainingConfig(
        local_epochs=1,
        optimizer="adam",
        loss="cross_entropy",
        lr=0.01,
        weight_decay=0.0,
        batch_size=8,
    )


def _agent_train_data() -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    data = {}
    for i, agent_id in enumerate(AGENT_IDS):
        generator = torch.Generator().manual_seed(i)
        features = torch.randn(16, INPUT_SHAPE[0], generator=generator)
        labels = torch.randint(0, NUM_CLASSES, (16,), generator=generator)
        data[agent_id] = (features, labels)
    return data


def _ring_graph() -> nx.Graph:
    graph = nx.cycle_graph(len(AGENT_IDS))
    return nx.relabel_nodes(graph, dict(enumerate(AGENT_IDS)))


def _common_kwargs() -> dict[str, Any]:
    return {
        "agent_ids": list(AGENT_IDS),
        "agent_train_data": _agent_train_data(),
        "model_config": ModelConfig(name=MODEL_TYPE, dropout=None),
        "model_type": MODEL_TYPE,
        "training_config": _training_config(),
        "input_shape": INPUT_SHAPE,
        "num_classes": NUM_CLASSES,
        "run_seed": 123,
        "device": torch.device("cpu"),
    }


def _build(name: str) -> Any:
    cls = ALGORITHM_CLASSES[name]
    kwargs = _common_kwargs()
    if name == "local":
        del kwargs["model_type"]
        return cls(**kwargs)
    if name == "centralized":
        del kwargs["model_type"]
        del kwargs["agent_ids"]
        agent_train_data: dict[str, tuple[torch.Tensor, torch.Tensor]] = kwargs.pop(
            "agent_train_data"
        )
        pooled_features = torch.cat([f for f, _ in agent_train_data.values()])
        pooled_labels = torch.cat([label for _, label in agent_train_data.values()])
        return cls(pooled_train_data=(pooled_features, pooled_labels), **kwargs)
    if name in ("col", "acol"):
        kwargs.update(
            graph=_ring_graph(), consensus_iterations=2, consensus_step_warmup_iterations=2
        )
    elif name == "cowl" or name == "acowl":
        kwargs.update(graph=_ring_graph(), consensus_iterations=2)
    elif name in (
        "sim_sacoal_kappa",
        "dis_sacoal_kappa",
        "sim_sacowal_kappa",
        "dis_sacowal_kappa",
    ):
        extra: dict[str, Any] = {
            "graph": _ring_graph(),
            "consensus_iterations": 2,
            "bootstrap_epochs": 1,
            "similarity_function": "cosine",
            "intra_coalition_probability": 0.8,
            "eta": "sim" if name.startswith("sim_") else "dis",
            "kappa": 0.5,
        }
        if "sacoal" in name:
            extra["consensus_step_warmup_iterations"] = 2
        kwargs.update(extra)
    elif name == "fedprox":
        kwargs.update(mu=0.1)
    return cls(**kwargs)


def _run_and_collect(name: str, num_actions: int) -> dict[str, Any]:
    algo = _build(name)
    init_result = algo.initialize()
    all_messages = list(init_result.messages)
    training_steps = init_result.training_steps
    training_samples = init_result.training_samples
    for _ in range(num_actions):
        result = algo.run_next_action()
        all_messages.extend(result.messages)
        training_steps += result.training_steps
        training_samples += result.training_samples

    models = algo.agent_models()
    flattened_params = {
        owner_id: torch.nn.utils.parameters_to_vector(model.parameters()).tolist()
        for owner_id, model in models.items()
    }
    message_tuples = [(m.type, m.sender, m.recipient, m.topic, m.num_bytes) for m in all_messages]
    return {
        "params": flattened_params,
        "messages": message_tuples,
        "training_steps": training_steps,
        "training_samples": training_samples,
    }


def test_model_init_is_identical_across_different_algorithms_for_the_same_seed() -> None:
    # partition_agents()/build_model() take no algorithm parameter at all, so
    # different algorithms consuming different amounts of their own internal
    # randomness (coalition/partner selection, topology sampling, ...) must
    # never perturb another agent's initial weights. Compare agent "a1"'s
    # freshly-constructed model (read before .initialize()/.run_next_action()
    # are ever called, so no algorithm-specific warmup/bootstrap training has
    # had a chance to run yet) across every non-centralized algorithm at the
    # same run_seed -- every one of them must start from bit-identical
    # weights.
    # Per-agent algorithms all key their models by agent id ("a1", ...);
    # fedavg/fedprox instead maintain one shared model keyed "server" -- each
    # group is compared against its own shared owner_id. SACoaL/SACowaL are
    # deliberately excluded from this cross-algorithm comparison: those
    # families give every one of their own agents the *same* shared initial
    # model (a fixed "shared_init" owner id, not the real agent id) so that
    # coalition formation compares agents' trained parameters rather than
    # incidental initialization differences -- see
    # test_sacoal_and_sacowal_variants_start_every_agent_from_the_same_model
    # below for that invariant.
    per_agent_algorithms = ["local", "col", "cowl", "acol", "acowl"]
    server_algorithms = ["fedavg", "fedprox"]

    for owner_id, names in (("a1", per_agent_algorithms), ("server", server_algorithms)):
        initial_params = {
            name: torch.nn.utils.parameters_to_vector(
                _build(name).agent_models()[owner_id].parameters()
            ).tolist()
            for name in names
        }
        reference = initial_params[names[0]]
        for name in names[1:]:
            assert initial_params[name] == pytest.approx(reference, abs=0.0), name


@pytest.mark.parametrize(
    "algorithm_name",
    ["sim_sacoal_kappa", "dis_sacoal_kappa", "sim_sacowal_kappa", "dis_sacowal_kappa"],
)
def test_sacoal_and_sacowal_variants_start_every_agent_from_the_same_model(
    algorithm_name: str,
) -> None:
    # SACoaL/SACowaL form coalitions by comparing agents' raw parameters
    # directly, so every agent must start from bit-identical weights --
    # otherwise coalition formation would reflect incidental initialization
    # similarity/dissimilarity rather than genuine semantic compatibility.
    models = _build(algorithm_name).agent_models()
    reference = torch.nn.utils.parameters_to_vector(models[AGENT_IDS[0]].parameters()).tolist()
    for agent_id in AGENT_IDS[1:]:
        params = torch.nn.utils.parameters_to_vector(models[agent_id].parameters()).tolist()
        assert params == pytest.approx(reference, abs=0.0), agent_id


@pytest.mark.parametrize(
    "algorithm_name",
    [
        "local",
        "centralized",
        "fedavg",
        "fedprox",
        "col",
        "cowl",
        "acol",
        "acowl",
        "sim_sacoal_kappa",
        "dis_sacoal_kappa",
        "sim_sacowal_kappa",
        "dis_sacowal_kappa",
    ],
)
def test_golden_determinism(algorithm_name: str) -> None:
    num_actions = 3
    result_1 = _run_and_collect(algorithm_name, num_actions)
    result_2 = _run_and_collect(algorithm_name, num_actions)

    assert result_1["training_steps"] == result_2["training_steps"]
    assert result_1["training_samples"] == result_2["training_samples"]
    assert result_1["messages"] == result_2["messages"]
    assert result_1["params"].keys() == result_2["params"].keys()
    for owner_id in result_1["params"]:
        p1 = result_1["params"][owner_id]
        p2 = result_2["params"][owner_id]
        assert p1 == pytest.approx(p2, abs=1e-6)
