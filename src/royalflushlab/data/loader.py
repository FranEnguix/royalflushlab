"""Dataset registry dispatch: resolves a ``DatasetConfig`` to a loaded bundle."""

from __future__ import annotations

from pathlib import Path

from royalflushlab.config.schemas.workload import DatasetConfig
from royalflushlab.data.base import DatasetBundle
from royalflushlab.data.cifar10 import load_cifar10
from royalflushlab.data.dry_bean import load_dry_bean
from royalflushlab.data.fashion_mnist import load_fashion_mnist
from royalflushlab.data.mnist import load_mnist
from royalflushlab.randomness import global_split_rng

DEFAULT_DATA_ROOT = Path.home() / ".cache" / "royalflushlab" / "datasets"


def load_dataset_bundle(
    dataset_config: DatasetConfig, *, run_seed: int, data_root: Path = DEFAULT_DATA_ROOT
) -> DatasetBundle:
    if dataset_config.name == "dry_bean":
        assert dataset_config.train_split is not None
        rng = global_split_rng(run_seed)
        return load_dry_bean(train_split=dataset_config.train_split, rng=rng, data_root=data_root)
    if dataset_config.name == "mnist":
        return load_mnist(data_root / "mnist")
    if dataset_config.name == "fashion_mnist":
        return load_fashion_mnist(data_root / "fashion_mnist")
    if dataset_config.name == "cifar10":
        return load_cifar10(data_root / "cifar10")
    raise ValueError(
        f"Unknown dataset '{dataset_config.name}'."
    )  # pragma: no cover - schema-guarded
