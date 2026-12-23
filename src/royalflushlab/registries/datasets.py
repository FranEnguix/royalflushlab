"""Dataset registry: adapter metadata used to validate workloads.

Sample counts are fixed, documented facts about each dataset's official
size, used only for coarse "is this many agents even possible" validation
at expansion time (design_decisions.md, item 9). The authoritative,
exact per-agent sample counts are produced at run time by the real
partitioner in :mod:`royalflushlab.data.partition`.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DatasetInfo:
    """Static metadata about one registered dataset."""

    key: str
    display_name: str
    kind: str  # "tabular" or "image"
    has_builtin_train_test_split: bool
    requires_train_split: bool
    compatible_model_families: tuple[str, ...]
    num_classes: int
    trainable_pool_size: int
    """Number of samples available for federated partitioning: the official
    train split for datasets with a built-in split, or the trainable
    fraction of the full dataset for datasets requiring a manual split."""


DATASET_REGISTRY: dict[str, DatasetInfo] = {
    "dry_bean": DatasetInfo(
        key="dry_bean",
        display_name="Dry Bean",
        kind="tabular",
        has_builtin_train_test_split=False,
        requires_train_split=True,
        compatible_model_families=("mlp",),
        num_classes=7,
        trainable_pool_size=13611,
    ),
    "mnist": DatasetInfo(
        key="mnist",
        display_name="MNIST",
        kind="image",
        has_builtin_train_test_split=True,
        requires_train_split=False,
        compatible_model_families=("mlp", "cnn", "mobilenet", "resnet"),
        num_classes=10,
        trainable_pool_size=60000,
    ),
    "fashion_mnist": DatasetInfo(
        key="fashion_mnist",
        display_name="FashionMNIST",
        kind="image",
        has_builtin_train_test_split=True,
        requires_train_split=False,
        compatible_model_families=("mlp", "cnn", "mobilenet", "resnet"),
        num_classes=10,
        trainable_pool_size=60000,
    ),
    "cifar10": DatasetInfo(
        key="cifar10",
        display_name="CIFAR-10",
        kind="image",
        has_builtin_train_test_split=True,
        requires_train_split=False,
        compatible_model_families=("mlp", "cnn", "mobilenet", "resnet"),
        num_classes=10,
        trainable_pool_size=50000,
    ),
}


def get_dataset_info(key: str) -> DatasetInfo:
    """Look up a dataset by its internal identifier.

    Raises:
        KeyError: if ``key`` is not a registered dataset.
    """
    return DATASET_REGISTRY[key]
