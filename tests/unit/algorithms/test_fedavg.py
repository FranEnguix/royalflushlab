from __future__ import annotations

from typing import Any

import pytest
import torch

import royalflushlab.algorithms.fedavg as fedavg_module
from royalflushlab.algorithms.fedavg import FedAvgAlgorithm
from royalflushlab.training.local_train import TrainResult


def test_fedavg_server_owner_and_communication_pattern(common_kwargs: dict[str, Any]) -> None:
    algo = FedAvgAlgorithm(**common_kwargs)
    assert set(algo.agent_models()) == {"server"}
    action = algo.run_next_action()
    agent_ids = common_kwargs["agent_ids"]
    # One broadcast + one upload message per agent.
    assert len(action.messages) == 2 * len(agent_ids)
    broadcast = [m for m in action.messages if m.topic == "initial_model_distribution"]
    uploads = [m for m in action.messages if m.topic == "client_update"]
    assert len(broadcast) == len(agent_ids)
    assert len(uploads) == len(agent_ids)
    assert all(m.sender == "server" for m in broadcast)
    assert all(m.recipient == "server" for m in uploads)


def test_fedavg_second_round_uses_server_broadcast_topic(common_kwargs: dict[str, Any]) -> None:
    algo = FedAvgAlgorithm(**common_kwargs)
    algo.run_next_action()
    action2 = algo.run_next_action()
    assert any(m.topic == "server_broadcast" for m in action2.messages)
    assert not any(m.topic == "initial_model_distribution" for m in action2.messages)


def test_fedavg_sample_weighted_aggregation_matches_hand_computation(
    common_kwargs: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    agent_ids = common_kwargs["agent_ids"]
    known_states = {
        agent_ids[0]: torch.tensor([1.0, 0.0]),
        agent_ids[1]: torch.tensor([0.0, 2.0]),
        agent_ids[2]: torch.tensor([4.0, 4.0]),
        agent_ids[3]: torch.tensor([-2.0, 1.0]),
    }
    sample_counts = {agent_ids[0]: 10, agent_ids[1]: 30, agent_ids[2]: 20, agent_ids[3]: 40}

    def fake_train_local(model: torch.nn.Module, *, owner_id: str, **kwargs: object) -> TrainResult:
        with torch.no_grad():
            flat = torch.nn.utils.parameters_to_vector(model.parameters())
            flat.zero_()
            flat[0] = known_states[owner_id][0]
            flat[1] = known_states[owner_id][1]
            torch.nn.utils.vector_to_parameters(flat, model.parameters())
        return TrainResult(optimizer_steps=1, training_samples=sample_counts[owner_id])

    monkeypatch.setattr(fedavg_module, "train_local", fake_train_local)

    algo = FedAvgAlgorithm(**common_kwargs)
    algo.run_next_action()

    total = sum(sample_counts.values())
    expected = torch.stack([(sample_counts[a] / total) * known_states[a] for a in agent_ids]).sum(
        dim=0
    )
    server_flat = torch.nn.utils.parameters_to_vector(algo.server_model.parameters())
    assert torch.allclose(server_flat[:2], expected, atol=1e-5)
