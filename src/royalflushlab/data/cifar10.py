"""CIFAR-10 dataset adapter: official torchvision train/test split."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from royalflushlab.data._image_common import LoaderFn, build_image_bundle
from royalflushlab.data.base import DatasetBundle

CIFAR10_CLASS_LABELS: tuple[str, ...] = (
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
)


def _default_loader(root: Path) -> tuple[Any, Any]:
    from torchvision.datasets import CIFAR10

    train_ds = CIFAR10(root=str(root), train=True, download=True)
    test_ds = CIFAR10(root=str(root), train=False, download=True)
    return train_ds, test_ds


def load_cifar10(root: Path, *, loader_fn: LoaderFn | None = None) -> DatasetBundle:
    loader = loader_fn or (lambda: _default_loader(root))
    return build_image_bundle(loader_fn=loader, class_labels=CIFAR10_CLASS_LABELS)
