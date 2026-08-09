from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from royalflushlab.data.dry_bean import load_dry_bean
from royalflushlab.randomness import global_split_rng


def _fake_fetch() -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(0)
    n_per_class = 40
    labels = ["SEKER", "BARBUNYA", "BOMBAY"]
    rows = []
    targets = []
    for label in labels:
        for _ in range(n_per_class):
            rows.append(rng.normal(loc=labels.index(label) * 10, scale=1.0, size=5))
            targets.append(label)
    features = pd.DataFrame(rows, columns=[f"f{i}" for i in range(5)])
    targets_series = pd.Series(targets, name="Class")
    return features, targets_series


def test_dry_bean_loader_is_hermetic_and_produces_expected_shapes() -> None:
    rng = global_split_rng(run_seed=1)
    bundle = load_dry_bean(train_split=0.8, rng=rng, fetch_fn=_fake_fetch)
    total = 120
    assert bundle.train_features.shape[0] + bundle.test_features.shape[0] == total
    assert bundle.train_features.shape[0] == round(total * 0.8)
    assert bundle.input_shape == (5,)
    assert {c.class_label for c in bundle.classes} == {"SEKER", "BARBUNYA", "BOMBAY"}


def test_dry_bean_class_ids_are_canonical_sorted_order() -> None:
    rng = global_split_rng(run_seed=1)
    bundle = load_dry_bean(train_split=0.8, rng=rng, fetch_fn=_fake_fetch)
    labels_by_id = {c.class_id: c.class_label for c in bundle.classes}
    assert labels_by_id == {0: "BARBUNYA", 1: "BOMBAY", 2: "SEKER"}


def test_dry_bean_split_is_stratified() -> None:
    rng = global_split_rng(run_seed=1)
    bundle = load_dry_bean(train_split=0.8, rng=rng, fetch_fn=_fake_fetch)
    train_counts = np.bincount(bundle.train_labels.numpy(), minlength=3)
    test_counts = np.bincount(bundle.test_labels.numpy(), minlength=3)
    # Each class should appear in both splits (stratified, not skewed to one class).
    assert (train_counts > 0).all()
    assert (test_counts > 0).all()


def test_dry_bean_reproducible_from_seed() -> None:
    bundle_1 = load_dry_bean(
        train_split=0.8, rng=global_split_rng(run_seed=7), fetch_fn=_fake_fetch
    )
    bundle_2 = load_dry_bean(
        train_split=0.8, rng=global_split_rng(run_seed=7), fetch_fn=_fake_fetch
    )
    assert bundle_1.train_labels.tolist() == bundle_2.train_labels.tolist()
    assert torch_allclose(bundle_1.train_features, bundle_2.train_features)


def torch_allclose(a: object, b: object) -> bool:
    import torch

    assert isinstance(a, torch.Tensor)
    assert isinstance(b, torch.Tensor)
    return bool(torch.allclose(a, b))


def test_dry_bean_no_leakage_between_train_and_test() -> None:
    bundle = load_dry_bean(train_split=0.8, rng=global_split_rng(run_seed=1), fetch_fn=_fake_fetch)
    train_rows = {tuple(row) for row in bundle.train_features.numpy().round(6).tolist()}
    test_rows = {tuple(row) for row in bundle.test_features.numpy().round(6).tolist()}
    assert train_rows.isdisjoint(test_rows)


def test_data_root_cache_miss_fetches_and_writes_cache_file(tmp_path: Path) -> None:
    # Without data_root, every run would hit the network; with it, a cache
    # miss must fetch once and persist the result so future runs never do.
    with patch("royalflushlab.data.dry_bean._fetch_raw", side_effect=_fake_fetch) as fetch:
        load_dry_bean(train_split=0.8, rng=global_split_rng(run_seed=1), data_root=tmp_path)
    fetch.assert_called_once()
    assert (tmp_path / "dry_bean" / "raw.csv").exists()


def test_data_root_cache_hit_never_calls_fetch(tmp_path: Path) -> None:
    with patch("royalflushlab.data.dry_bean._fetch_raw", side_effect=_fake_fetch):
        load_dry_bean(train_split=0.8, rng=global_split_rng(run_seed=1), data_root=tmp_path)

    with patch("royalflushlab.data.dry_bean._fetch_raw", side_effect=AssertionError("network hit")):
        # Must not raise: the cache file from the first call satisfies this load.
        bundle = load_dry_bean(
            train_split=0.8, rng=global_split_rng(run_seed=1), data_root=tmp_path
        )
    assert bundle.train_features.shape[0] + bundle.test_features.shape[0] == 120


def test_data_root_cache_round_trip_matches_original_bundle(tmp_path: Path) -> None:
    with patch("royalflushlab.data.dry_bean._fetch_raw", side_effect=_fake_fetch):
        first = load_dry_bean(train_split=0.8, rng=global_split_rng(run_seed=1), data_root=tmp_path)
    with patch("royalflushlab.data.dry_bean._fetch_raw", side_effect=AssertionError("network hit")):
        second = load_dry_bean(
            train_split=0.8, rng=global_split_rng(run_seed=1), data_root=tmp_path
        )
    assert torch_allclose(first.train_features, second.train_features)
    assert first.train_labels.tolist() == second.train_labels.tolist()


def test_fetch_fn_bypasses_caching_entirely(tmp_path: Path) -> None:
    # An explicit fetch_fn (the test-hermeticity seam) must never be cached
    # to disk and must never consult an existing cache file either.
    (tmp_path / "dry_bean").mkdir()
    (tmp_path / "dry_bean" / "raw.csv").write_text("poisoned", encoding="utf-8")
    bundle = load_dry_bean(
        train_split=0.8, rng=global_split_rng(run_seed=1), fetch_fn=_fake_fetch, data_root=tmp_path
    )
    assert bundle.train_features.shape[0] + bundle.test_features.shape[0] == 120
