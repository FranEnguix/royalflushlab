from __future__ import annotations

import pytest
import torch
from torch import nn

from royalflushlab.artifacts.model_distance import relative_model_distance


def _model(*weights: float) -> nn.Module:
    model = nn.Linear(len(weights), 1, bias=False)
    with torch.no_grad():
        model.weight.copy_(torch.tensor([weights]))
    return model


def test_identical_models_have_no_distance() -> None:
    assert relative_model_distance([_model(3.0, 4.0), _model(3.0, 4.0)]) == 0.0


def test_distance_is_relative_to_the_average_model() -> None:
    # Average (3, 4), norm 5; both models are at distance 1 from it.
    assert relative_model_distance([_model(3.0, 5.0), _model(3.0, 3.0)]) == pytest.approx(0.2)


def test_batch_normalization_statistics_do_not_count() -> None:
    first, second = nn.BatchNorm1d(2), nn.BatchNorm1d(2)
    second.running_mean = torch.full((2,), 100.0)
    assert relative_model_distance([first, second]) == 0.0


def test_no_models_is_an_error() -> None:
    with pytest.raises(ValueError, match="At least one"):
        relative_model_distance([])
