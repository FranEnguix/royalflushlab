"""Shared conversion logic for torchvision-backed image dataset adapters."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Protocol

import numpy as np
import torch

from royalflushlab.data.base import ClassInfo, DatasetBundle


class TorchvisionLike(Protocol):
    data: Any
    targets: Any


LoaderFn = Callable[[], tuple[TorchvisionLike, TorchvisionLike]]


def _to_tensors(dataset: TorchvisionLike) -> tuple[torch.Tensor, torch.Tensor]:
    features = torch.as_tensor(np.asarray(dataset.data))
    labels = torch.as_tensor(np.asarray(dataset.targets)).long()
    if features.ndim == 3:  # [N, H, W] grayscale -> add a channel dimension
        features = features.unsqueeze(1)
    elif features.ndim == 4:  # [N, H, W, C] -> [N, C, H, W]
        features = features.permute(0, 3, 1, 2)
    else:
        raise ValueError(f"Unexpected image tensor rank: {features.ndim}")
    return features.float() / 255.0, labels


def build_image_bundle(*, loader_fn: LoaderFn, class_labels: tuple[str, ...]) -> DatasetBundle:
    """Build a :class:`DatasetBundle` from a train/test dataset pair.

    ``loader_fn`` is the only network-touching seam; tests supply a fake
    returning tiny in-memory tensors instead of downloading real data.
    """
    train_ds, test_ds = loader_fn()
    train_features, train_labels = _to_tensors(train_ds)
    test_features, test_labels = _to_tensors(test_ds)
    classes = tuple(
        ClassInfo(class_id=i, class_label=label) for i, label in enumerate(class_labels)
    )
    return DatasetBundle(
        train_features=train_features,
        train_labels=train_labels,
        test_features=test_features,
        test_labels=test_labels,
        classes=classes,
        input_shape=tuple(train_features.shape[1:]),
    )
