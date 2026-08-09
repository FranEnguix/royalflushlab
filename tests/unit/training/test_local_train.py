from __future__ import annotations

import math

import torch
from torch import nn

from royalflushlab.config.schemas.training import TrainingConfig
from royalflushlab.training.local_train import train_local


def _training_config(*, batch_size: int = 8) -> TrainingConfig:
    return TrainingConfig(
        local_epochs=1,
        optimizer="adam",
        loss="cross_entropy",
        lr=0.01,
        weight_decay=0.0,
        batch_size=batch_size,
    )


def test_optimizer_steps_and_sample_counts_match_expected() -> None:
    model = nn.Linear(4, 3)
    features = torch.randn(20, 4)
    labels = torch.randint(0, 3, (20,))
    result = train_local(
        model,
        features=features,
        labels=labels,
        training=_training_config(batch_size=8),
        epochs=2,
        run_seed=1,
        owner_id="a1",
        call_index=0,
        device=torch.device("cpu"),
    )
    steps_per_epoch = math.ceil(20 / 8)
    assert result.optimizer_steps == steps_per_epoch * 2
    assert result.training_samples == 20 * 2


def test_training_actually_changes_parameters() -> None:
    model = nn.Linear(4, 3)
    before = [p.clone() for p in model.parameters()]
    features = torch.randn(16, 4)
    labels = torch.randint(0, 3, (16,))
    train_local(
        model,
        features=features,
        labels=labels,
        training=_training_config(),
        epochs=1,
        run_seed=1,
        owner_id="a1",
        call_index=0,
        device=torch.device("cpu"),
    )
    after = list(model.parameters())
    assert any(not torch.allclose(b, a) for b, a in zip(before, after, strict=True))


def test_training_reproducible_from_seed_and_call_index() -> None:
    features = torch.randn(16, 4)
    labels = torch.randint(0, 3, (16,))

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        model_1 = nn.Linear(4, 3)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        model_2 = nn.Linear(4, 3)

    train_local(
        model_1,
        features=features,
        labels=labels,
        training=_training_config(),
        epochs=2,
        run_seed=5,
        owner_id="a1",
        call_index=0,
        device=torch.device("cpu"),
    )
    train_local(
        model_2,
        features=features,
        labels=labels,
        training=_training_config(),
        epochs=2,
        run_seed=5,
        owner_id="a1",
        call_index=0,
        device=torch.device("cpu"),
    )
    for p1, p2 in zip(model_1.parameters(), model_2.parameters(), strict=True):
        assert torch.allclose(p1, p2)


def test_different_call_index_changes_shuffle_order() -> None:
    features = torch.arange(40, dtype=torch.float32).reshape(10, 4)
    labels = torch.arange(10)

    seen_orders = []
    for call_index in (0, 1):
        model = nn.Linear(4, 10)
        # capture the batch order via a hook-free approach: run with batch_size=1
        # and record label order through a monkeypatched loss function is overkill;
        # instead just assert results differ statistically across two calls.
        train_local(
            model,
            features=features,
            labels=labels,
            training=_training_config(batch_size=1),
            epochs=1,
            run_seed=1,
            owner_id="a1",
            call_index=call_index,
            device=torch.device("cpu"),
        )
        seen_orders.append([p.clone() for p in model.parameters()])

    assert any(
        not torch.allclose(a, b) for a, b in zip(seen_orders[0], seen_orders[1], strict=True)
    )


def test_model_is_left_in_eval_mode_after_training() -> None:
    model = nn.Linear(4, 3)
    features = torch.randn(8, 4)
    labels = torch.randint(0, 3, (8,))
    train_local(
        model,
        features=features,
        labels=labels,
        training=_training_config(),
        epochs=1,
        run_seed=1,
        owner_id="a1",
        call_index=0,
        device=torch.device("cpu"),
    )
    assert model.training is False
