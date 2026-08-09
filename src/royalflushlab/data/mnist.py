"""MNIST dataset adapter: official torchvision train/test split."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from royalflushlab.data._image_common import LoaderFn, build_image_bundle
from royalflushlab.data.base import DatasetBundle

MNIST_CLASS_LABELS: tuple[str, ...] = tuple(str(i) for i in range(10))


def _default_loader(root: Path) -> tuple[Any, Any]:
    from torchvision.datasets import MNIST

    train_ds = MNIST(root=str(root), train=True, download=True)
    test_ds = MNIST(root=str(root), train=False, download=True)
    return train_ds, test_ds


def load_mnist(root: Path, *, loader_fn: LoaderFn | None = None) -> DatasetBundle:
    loader = loader_fn or (lambda: _default_loader(root))
    return build_image_bundle(loader_fn=loader, class_labels=MNIST_CLASS_LABELS)
