"""FashionMNIST dataset adapter: official torchvision train/test split."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from royalflushlab.data._image_common import LoaderFn, build_image_bundle
from royalflushlab.data.base import DatasetBundle

FASHION_MNIST_CLASS_LABELS: tuple[str, ...] = (
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
)


def _default_loader(root: Path) -> tuple[Any, Any]:
    from torchvision.datasets import FashionMNIST

    train_ds = FashionMNIST(root=str(root), train=True, download=True)
    test_ds = FashionMNIST(root=str(root), train=False, download=True)
    return train_ds, test_ds


def load_fashion_mnist(root: Path, *, loader_fn: LoaderFn | None = None) -> DatasetBundle:
    loader = loader_fn or (lambda: _default_loader(root))
    return build_image_bundle(loader_fn=loader, class_labels=FASHION_MNIST_CLASS_LABELS)
