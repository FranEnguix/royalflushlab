from __future__ import annotations

import pytest
import torch

from royalflushlab.algorithms.compatibility import (
    cosine_compatibility,
    euclidean_compatibility,
    pearson_compatibility,
)


@pytest.fixture
def random_vectors() -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(0)
    u = torch.randn(10, generator=generator)
    v = torch.randn(10, generator=generator)
    return u, v


def test_cosine_identical_vectors_is_one() -> None:
    u = torch.tensor([1.0, 2.0, 3.0])
    assert cosine_compatibility(u, u) == pytest.approx(1.0, abs=1e-5)


def test_cosine_opposite_vectors_is_zero() -> None:
    u = torch.tensor([1.0, 2.0, 3.0])
    assert cosine_compatibility(u, -u) == pytest.approx(0.0, abs=1e-5)


def test_cosine_orthogonal_vectors_is_half() -> None:
    u = torch.tensor([1.0, 0.0])
    v = torch.tensor([0.0, 1.0])
    assert cosine_compatibility(u, v) == pytest.approx(0.5, abs=1e-5)


def test_cosine_range_is_bounded(random_vectors: tuple[torch.Tensor, torch.Tensor]) -> None:
    u, v = random_vectors
    assert 0.0 <= cosine_compatibility(u, v) <= 1.0


def test_pearson_identical_vectors_is_one() -> None:
    u = torch.tensor([1.0, 2.0, 3.0, 4.0])
    assert pearson_compatibility(u, u) == pytest.approx(1.0, abs=1e-5)


def test_pearson_linearly_anticorrelated_is_zero() -> None:
    u = torch.tensor([1.0, 2.0, 3.0, 4.0])
    v = -u
    assert pearson_compatibility(u, v) == pytest.approx(0.0, abs=1e-5)


def test_pearson_range_is_bounded(random_vectors: tuple[torch.Tensor, torch.Tensor]) -> None:
    u, v = random_vectors
    assert 0.0 <= pearson_compatibility(u, v) <= 1.0


def test_euclidean_identical_vectors_is_one() -> None:
    u = torch.tensor([1.0, 2.0, 3.0])
    assert euclidean_compatibility(u, u) == pytest.approx(1.0, abs=1e-5)


def test_euclidean_opposite_unit_vectors_is_zero() -> None:
    u = torch.tensor([1.0, 0.0])
    v = torch.tensor([-1.0, 0.0])
    assert euclidean_compatibility(u, v) == pytest.approx(0.0, abs=1e-5)


def test_euclidean_range_is_bounded(random_vectors: tuple[torch.Tensor, torch.Tensor]) -> None:
    u, v = random_vectors
    assert 0.0 <= euclidean_compatibility(u, v) <= 1.0


def test_near_zero_norm_safeguard_does_not_produce_nan_or_out_of_range() -> None:
    u = torch.tensor([0.0, 0.0, 0.0])
    v = torch.tensor([0.0, 0.0, 0.0])
    for fn in (cosine_compatibility, pearson_compatibility, euclidean_compatibility):
        result = fn(u, v)
        assert result == result  # not NaN
        assert 0.0 <= result <= 1.0
