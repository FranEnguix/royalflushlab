from __future__ import annotations

import pytest
import torch

from royalflushlab.config.schemas.workload import ModelConfig
from royalflushlab.models.build import build_model


def test_mlp_forward_shape_on_tabular_input() -> None:
    model = build_model(
        ModelConfig(name="mlp64_32", dropout=0.1),
        input_shape=(16,),
        num_classes=7,
        run_seed=1,
        owner_id="a1",
    )
    out = model(torch.randn(4, 16))
    assert out.shape == (4, 7)


def test_mlp_forward_shape_on_flattened_image_input() -> None:
    model = build_model(
        ModelConfig(name="mlp128", dropout=None),
        input_shape=(1, 28, 28),
        num_classes=10,
        run_seed=1,
        owner_id="a1",
    )
    out = model(torch.randn(3, 1, 28, 28))
    assert out.shape == (3, 10)


def test_cnn_forward_shape_grayscale() -> None:
    model = build_model(
        ModelConfig(name="cnn_small", dropout=0.2),
        input_shape=(1, 28, 28),
        num_classes=10,
        run_seed=1,
        owner_id="a1",
    )
    out = model(torch.randn(2, 1, 28, 28))
    assert out.shape == (2, 10)


def test_cnn_forward_shape_rgb() -> None:
    model = build_model(
        ModelConfig(name="cnn_small", dropout=0.0),
        input_shape=(3, 32, 32),
        num_classes=10,
        run_seed=1,
        owner_id="a1",
    )
    out = model(torch.randn(2, 3, 32, 32))
    assert out.shape == (2, 10)


def test_mobilenet_forward_shape_grayscale() -> None:
    model = build_model(
        ModelConfig(name="mobilenet_v3_small", dropout=None),
        input_shape=(1, 28, 28),
        num_classes=10,
        run_seed=1,
        owner_id="a1",
    )
    out = model(torch.randn(2, 1, 28, 28))
    assert out.shape == (2, 10)


def test_mobilenet_forward_shape_rgb() -> None:
    model = build_model(
        ModelConfig(name="mobilenet_v3_small", dropout=None),
        input_shape=(3, 32, 32),
        num_classes=10,
        run_seed=1,
        owner_id="a1",
    )
    out = model(torch.randn(2, 3, 32, 32))
    assert out.shape == (2, 10)


def test_model_init_reproducible_from_seed() -> None:
    m1 = build_model(
        ModelConfig(name="mlp64_32", dropout=0.1),
        input_shape=(16,),
        num_classes=7,
        run_seed=42,
        owner_id="a1",
    )
    m2 = build_model(
        ModelConfig(name="mlp64_32", dropout=0.1),
        input_shape=(16,),
        num_classes=7,
        run_seed=42,
        owner_id="a1",
    )
    for p1, p2 in zip(m1.parameters(), m2.parameters(), strict=True):
        assert torch.allclose(p1, p2)


def test_model_init_differs_per_owner() -> None:
    m1 = build_model(
        ModelConfig(name="mlp64_32", dropout=0.1),
        input_shape=(16,),
        num_classes=7,
        run_seed=42,
        owner_id="a1",
    )
    m2 = build_model(
        ModelConfig(name="mlp64_32", dropout=0.1),
        input_shape=(16,),
        num_classes=7,
        run_seed=42,
        owner_id="a2",
    )
    params_equal = all(
        torch.allclose(p1, p2) for p1, p2 in zip(m1.parameters(), m2.parameters(), strict=True)
    )
    assert not params_equal


def test_model_init_does_not_leak_global_rng_state() -> None:
    before = torch.get_rng_state()
    build_model(
        ModelConfig(name="mlp64_32", dropout=0.1),
        input_shape=(16,),
        num_classes=7,
        run_seed=42,
        owner_id="a1",
    )
    after = torch.get_rng_state()
    assert torch.equal(before, after)


@pytest.mark.parametrize("shape", [(1, 28, 28), (3, 32, 32)])
def test_resnet_has_eight_layers_and_no_buffers(shape: tuple[int, int, int]) -> None:
    model = build_model(
        ModelConfig(name="resnet8_gn", dropout=None),
        input_shape=shape,
        num_classes=10,
        run_seed=1,
        owner_id="a1",
    )
    assert model(torch.randn(2, *shape)).shape == (2, 10)
    assert list(model.buffers()) == []
    # Seven 3x3 convolutions and the classifier; 1x1 shortcuts are not counted.
    weighted = [p for p in model.parameters() if p.ndim == 2 or p.shape[-1] == 3]
    assert len(weighted) == 8
