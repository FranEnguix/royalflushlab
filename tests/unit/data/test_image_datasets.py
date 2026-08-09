from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from royalflushlab.data.cifar10 import CIFAR10_CLASS_LABELS, load_cifar10
from royalflushlab.data.fashion_mnist import FASHION_MNIST_CLASS_LABELS, load_fashion_mnist
from royalflushlab.data.mnist import MNIST_CLASS_LABELS, load_mnist


@dataclass
class _FakeTorchvisionDataset:
    data: object
    targets: object


def _fake_grayscale_pair(
    n_train: int, n_test: int, num_classes: int
) -> tuple[_FakeTorchvisionDataset, _FakeTorchvisionDataset]:
    rng = np.random.default_rng(0)
    train = _FakeTorchvisionDataset(
        data=(rng.random((n_train, 28, 28)) * 255).astype(np.uint8),
        targets=rng.integers(0, num_classes, size=n_train),
    )
    test = _FakeTorchvisionDataset(
        data=(rng.random((n_test, 28, 28)) * 255).astype(np.uint8),
        targets=rng.integers(0, num_classes, size=n_test),
    )
    return train, test


def _fake_rgb_pair(
    n_train: int, n_test: int, num_classes: int
) -> tuple[_FakeTorchvisionDataset, _FakeTorchvisionDataset]:
    rng = np.random.default_rng(0)
    train = _FakeTorchvisionDataset(
        data=(rng.random((n_train, 32, 32, 3)) * 255).astype(np.uint8),
        targets=list(rng.integers(0, num_classes, size=n_train)),
    )
    test = _FakeTorchvisionDataset(
        data=(rng.random((n_test, 32, 32, 3)) * 255).astype(np.uint8),
        targets=list(rng.integers(0, num_classes, size=n_test)),
    )
    return train, test


def test_mnist_hermetic_load_and_shape() -> None:
    bundle = load_mnist(root=object(), loader_fn=lambda: _fake_grayscale_pair(20, 10, 10))  # type: ignore[arg-type]
    assert bundle.train_features.shape == (20, 1, 28, 28)
    assert bundle.test_features.shape == (10, 1, 28, 28)
    assert bundle.input_shape == (1, 28, 28)
    assert len(bundle.classes) == 10
    assert [c.class_label for c in bundle.classes] == list(MNIST_CLASS_LABELS)
    assert bundle.train_features.max() <= 1.0 and bundle.train_features.min() >= 0.0


def test_fashion_mnist_hermetic_load_and_shape() -> None:
    bundle = load_fashion_mnist(
        root=object(),  # type: ignore[arg-type]
        loader_fn=lambda: _fake_grayscale_pair(15, 5, 10),
    )
    assert bundle.train_features.shape == (15, 1, 28, 28)
    assert [c.class_label for c in bundle.classes] == list(FASHION_MNIST_CLASS_LABELS)


def test_cifar10_hermetic_load_and_shape() -> None:
    bundle = load_cifar10(root=object(), loader_fn=lambda: _fake_rgb_pair(12, 6, 10))  # type: ignore[arg-type]
    assert bundle.train_features.shape == (12, 3, 32, 32)
    assert bundle.test_features.shape == (6, 3, 32, 32)
    assert bundle.input_shape == (3, 32, 32)
    assert [c.class_label for c in bundle.classes] == list(CIFAR10_CLASS_LABELS)


def test_image_dataset_labels_are_int64_tensor() -> None:
    bundle = load_mnist(root=object(), loader_fn=lambda: _fake_grayscale_pair(5, 5, 10))  # type: ignore[arg-type]
    assert bundle.train_labels.dtype == torch.int64
