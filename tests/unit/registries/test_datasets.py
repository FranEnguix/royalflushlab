from __future__ import annotations

import pytest

from royalflushlab.registries.datasets import DATASET_REGISTRY, get_dataset_info


def test_all_documented_datasets_registered() -> None:
    assert set(DATASET_REGISTRY) == {"dry_bean", "mnist", "fashion_mnist", "cifar10"}


def test_dry_bean_is_tabular_and_mlp_only() -> None:
    info = get_dataset_info("dry_bean")
    assert info.kind == "tabular"
    assert info.compatible_model_families == ("mlp",)
    assert info.requires_train_split is True
    assert info.has_builtin_train_test_split is False


@pytest.mark.parametrize("key", ["mnist", "fashion_mnist", "cifar10"])
def test_image_datasets_support_all_families(key: str) -> None:
    info = get_dataset_info(key)
    assert info.kind == "image"
    assert set(info.compatible_model_families) == {"mlp", "cnn", "mobilenet", "resnet"}
    assert info.has_builtin_train_test_split is True
    assert info.requires_train_split is False


def test_unknown_dataset_raises_key_error() -> None:
    with pytest.raises(KeyError):
        get_dataset_info("not_a_dataset")
