from __future__ import annotations

import pytest
import torch
from torch import nn

from royalflushlab.algorithms.fingerprint import (
    Fingerprint,
    compute_fingerprint,
    fingerprint_distance,
)

CPU = torch.device("cpu")


def _identity_encoder() -> nn.Sequential:
    """The last linear layer's input is the raw example."""
    return nn.Sequential(nn.Flatten(), nn.Linear(3, 2))


def _examples(*, shift: float, seed: int, count: int = 200) -> torch.Tensor:
    return torch.randn(count, 3, generator=torch.Generator().manual_seed(seed)) + shift


def test_summarizes_the_input_of_the_last_linear_layer() -> None:
    examples = _examples(shift=1.0, seed=0, count=3000)
    result = compute_fingerprint(_identity_encoder(), examples, device=CPU)
    assert torch.allclose(result.mean, examples.double().mean(dim=0))
    assert result.variance == pytest.approx(float(examples.double().var(dim=0).sum()))
    assert result.num_samples == 3000
    assert result.num_bytes == (3 + 2) * 4


def test_leaves_the_model_as_it_was() -> None:
    model = _identity_encoder().train()
    before = [p.clone() for p in model.parameters()]
    compute_fingerprint(model, _examples(shift=0, seed=0), device=CPU)
    assert model.training
    assert not model[1]._forward_pre_hooks
    assert all(torch.equal(a, b) for a, b in zip(before, model.parameters(), strict=True))


def test_distance_removes_the_noise_and_is_relative_to_the_spread() -> None:
    first = Fingerprint(mean=torch.tensor([0.0, 0.0]), variance=4.0, num_samples=8)
    second = Fingerprint(mean=torch.tensor([3.0, 0.0]), variance=2.0, num_samples=4)
    assert fingerprint_distance(first, second) == pytest.approx((9 - 4 / 8 - 2 / 4) / 3)
    assert fingerprint_distance(second, first) == fingerprint_distance(first, second)


def test_samples_of_the_same_data_are_closer_than_shifted_ones() -> None:
    encoder = _identity_encoder()
    prints = [
        compute_fingerprint(encoder, _examples(shift=shift, seed=seed), device=CPU)
        for seed, shift in enumerate((0.0, 0.0, 1.0))
    ]
    assert fingerprint_distance(prints[0], prints[1]) < 0.02
    assert fingerprint_distance(prints[0], prints[2]) > 0.5


def test_constant_data() -> None:
    zeros = Fingerprint(mean=torch.zeros(2), variance=0.0, num_samples=5)
    ones = Fingerprint(mean=torch.ones(2), variance=0.0, num_samples=5)
    assert fingerprint_distance(zeros, zeros) == 0
    assert fingerprint_distance(zeros, ones) == float("inf")


def test_rejects_inputs_that_cannot_be_summarized() -> None:
    with pytest.raises(ValueError, match="linear layer"):
        compute_fingerprint(nn.Flatten(), _examples(shift=0, seed=0), device=CPU)
    with pytest.raises(ValueError, match="two examples"):
        compute_fingerprint(_identity_encoder(), torch.zeros(1, 3), device=CPU)
