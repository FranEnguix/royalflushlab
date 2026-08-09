"""``load_dataset_bundle`` dispatch: every dataset resolves to its own
stable subdirectory under ``data_root``, so repeated runs against the same
``data_root`` reuse one on-disk cache instead of downloading (or scanning a
fresh directory) every time.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from royalflushlab.config.schemas.workload import DatasetConfig
from royalflushlab.data.loader import load_dataset_bundle


def test_fashion_mnist_dispatches_to_its_own_cache_subdirectory(tmp_path: Path) -> None:
    captured: dict[str, Path] = {}

    def fake_load(root: Path, *, loader_fn: object = None) -> object:
        captured["root"] = root
        return "bundle"

    with patch("royalflushlab.data.loader.load_fashion_mnist", fake_load):
        load_dataset_bundle(
            DatasetConfig(name="fashion_mnist", train_split=None), run_seed=1, data_root=tmp_path
        )

    assert captured["root"] == tmp_path / "fashion_mnist"


def test_mnist_dispatches_to_its_own_cache_subdirectory(tmp_path: Path) -> None:
    captured: dict[str, Path] = {}

    def fake_load(root: Path, *, loader_fn: object = None) -> object:
        captured["root"] = root
        return "bundle"

    with patch("royalflushlab.data.loader.load_mnist", fake_load):
        load_dataset_bundle(
            DatasetConfig(name="mnist", train_split=None), run_seed=1, data_root=tmp_path
        )

    assert captured["root"] == tmp_path / "mnist"


def test_cifar10_dispatches_to_its_own_cache_subdirectory(tmp_path: Path) -> None:
    captured: dict[str, Path] = {}

    def fake_load(root: Path, *, loader_fn: object = None) -> object:
        captured["root"] = root
        return "bundle"

    with patch("royalflushlab.data.loader.load_cifar10", fake_load):
        load_dataset_bundle(
            DatasetConfig(name="cifar10", train_split=None), run_seed=1, data_root=tmp_path
        )

    assert captured["root"] == tmp_path / "cifar10"


def test_repeated_calls_with_the_same_data_root_resolve_to_the_same_path(tmp_path: Path) -> None:
    # This is the actual "cached, not re-downloaded every time" guarantee:
    # the resolved root is a deterministic function of data_root alone, so
    # torchvision's own download=True sees the same directory on every call
    # and skips re-downloading once the files are already there.
    seen: list[Path] = []

    def fake_load(root: Path, *, loader_fn: object = None) -> object:
        seen.append(root)
        return "bundle"

    with patch("royalflushlab.data.loader.load_fashion_mnist", fake_load):
        load_dataset_bundle(
            DatasetConfig(name="fashion_mnist", train_split=None), run_seed=1, data_root=tmp_path
        )
        load_dataset_bundle(
            DatasetConfig(name="fashion_mnist", train_split=None), run_seed=2, data_root=tmp_path
        )

    assert seen[0] == seen[1]
