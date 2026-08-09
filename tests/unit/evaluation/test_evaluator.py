from __future__ import annotations

import torch
from torch import nn

from royalflushlab.evaluation.evaluator import evaluate_model


def test_confusion_matrix_shape_and_sum_invariants() -> None:
    model = nn.Linear(4, 3)
    features = torch.randn(20, 4)
    labels = torch.randint(0, 3, (20,))
    result = evaluate_model(
        model,
        features=features,
        labels=labels,
        class_ids=[0, 1, 2],
        loss_fn=nn.CrossEntropyLoss(),
        device=torch.device("cpu"),
    )
    assert result.confusion_matrix.shape == (3, 3)
    assert result.confusion_matrix.sum() == 20
    assert result.num_samples == 20
    assert (result.confusion_matrix >= 0).all()


def test_evaluate_model_restores_training_mode() -> None:
    model = nn.Linear(4, 2)
    model.train()
    features = torch.randn(10, 4)
    labels = torch.randint(0, 2, (10,))
    evaluate_model(
        model,
        features=features,
        labels=labels,
        class_ids=[0, 1],
        loss_fn=nn.CrossEntropyLoss(),
        device=torch.device("cpu"),
    )
    assert model.training is True


def test_evaluate_model_does_not_compute_gradients() -> None:
    model = nn.Linear(4, 2)
    features = torch.randn(6, 4)
    labels = torch.randint(0, 2, (6,))
    evaluate_model(
        model,
        features=features,
        labels=labels,
        class_ids=[0, 1],
        loss_fn=nn.CrossEntropyLoss(),
        device=torch.device("cpu"),
    )
    for p in model.parameters():
        assert p.grad is None
