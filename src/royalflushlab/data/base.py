"""Shared dataset types returned by every dataset adapter."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class ClassInfo:
    class_id: int
    class_label: str


@dataclass(frozen=True)
class DatasetBundle:
    """The result of loading one dataset: untouched global test data plus the
    trainable pool that will later be partitioned across agents.

    ``train_features``/``train_labels`` is the trainable pool: the official
    train split for datasets with a built-in split, or the train/validation
    fraction of a stratified global split for datasets without one.
    ``test_features``/``test_labels`` is the untouched global test set.
    """

    train_features: torch.Tensor
    train_labels: torch.Tensor
    test_features: torch.Tensor
    test_labels: torch.Tensor
    classes: tuple[ClassInfo, ...]
    input_shape: tuple[int, ...]

    def __post_init__(self) -> None:
        if self.train_features.shape[0] != self.train_labels.shape[0]:
            raise ValueError("train_features and train_labels must have the same length.")
        if self.test_features.shape[0] != self.test_labels.shape[0]:
            raise ValueError("test_features and test_labels must have the same length.")
        num_classes = len(self.classes)
        train_ids = {int(c) for c in torch.unique(self.train_labels).tolist()}
        test_ids = {int(c) for c in torch.unique(self.test_labels).tolist()}
        valid_ids = set(range(num_classes))
        if not train_ids <= valid_ids or not test_ids <= valid_ids:
            raise ValueError("Label values must be canonical class IDs in [0, num_classes).")
