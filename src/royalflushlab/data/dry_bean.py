"""Dry Bean dataset adapter: stratified global split (no official split)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from royalflushlab.data.base import ClassInfo, DatasetBundle

FetchFn = Callable[[], tuple[pd.DataFrame, pd.Series]]

UCI_REPO_ID = 602
_TARGET_COLUMN = "__target__"


def _fetch_raw() -> tuple[pd.DataFrame, pd.Series]:
    """Fetch the raw Dry Bean features/targets from the UCI ML repository.

    This is the network-touching seam; tests monkeypatch ``fetch_fn`` in
    :func:`load_dry_bean` instead of calling this function, so the test
    suite never requires network access.
    """
    from ucimlrepo import fetch_ucirepo

    dataset = fetch_ucirepo(id=UCI_REPO_ID)
    features: pd.DataFrame = dataset.data.features
    targets: pd.Series = dataset.data.targets.iloc[:, 0]
    return features, targets


def _cache_path(data_root: Path) -> Path:
    return data_root / "dry_bean" / "raw.csv"


def _load_from_cache(cache_path: Path) -> tuple[pd.DataFrame, pd.Series] | None:
    if not cache_path.exists():
        return None
    combined = pd.read_csv(cache_path)
    targets = combined.pop(_TARGET_COLUMN)
    return combined, targets


def _save_to_cache(cache_path: Path, features: pd.DataFrame, targets: pd.Series) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    combined = features.copy()
    combined[_TARGET_COLUMN] = targets.to_numpy()
    combined.to_csv(cache_path, index=False)


def load_dry_bean(
    *,
    train_split: float,
    rng: np.random.Generator,
    fetch_fn: FetchFn | None = None,
    data_root: Path | None = None,
) -> DatasetBundle:
    """Load Dry Bean and produce a stratified global train/validation-vs-test split.

    Args:
        train_split: Fraction of samples kept for the trainable pool (the
            remainder is the untouched global test set).
        rng: The dedicated ``global_split`` substream (deterministic from the
            run seed); only its integer draw seeds scikit-learn's split.
        fetch_fn: Injectable data source, defaulting to the real UCI fetch.
            When given, caching is bypassed entirely (used by tests to stay
            hermetic).
        data_root: Local cache directory. On a cache hit, no network access
            occurs at all; on a miss, the real UCI fetch result is cached
            here for every subsequent run. Without this, every single run
            would re-fetch the same immutable dataset over the network,
            making a multi-run study fully dependent on the remote server's
            availability for its entire duration.

    Features are standardized (zero mean, unit variance) using statistics
    fit on the trainable pool only, then applied to the test pool, so no
    test information leaks into preprocessing.
    """
    if fetch_fn is not None:
        features_df, targets_series = fetch_fn()
    else:
        cache_path = _cache_path(data_root) if data_root is not None else None
        cached = _load_from_cache(cache_path) if cache_path is not None else None
        if cached is not None:
            features_df, targets_series = cached
        else:
            features_df, targets_series = _fetch_raw()
            if cache_path is not None:
                _save_to_cache(cache_path, features_df, targets_series)

    labels_sorted = sorted(targets_series.unique().tolist())
    classes = tuple(
        ClassInfo(class_id=i, class_label=label) for i, label in enumerate(labels_sorted)
    )
    label_to_id = {label: info.class_id for label, info in zip(labels_sorted, classes, strict=True)}

    y = targets_series.map(label_to_id).to_numpy(dtype=np.int64)
    x = features_df.to_numpy(dtype=np.float64)

    split_seed = int(rng.integers(0, 2**31 - 1))
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, train_size=train_split, stratify=y, random_state=split_seed
    )

    scaler = StandardScaler().fit(x_train)
    x_train = scaler.transform(x_train)
    x_test = scaler.transform(x_test)

    return DatasetBundle(
        train_features=torch.from_numpy(x_train).float(),
        train_labels=torch.from_numpy(y_train).long(),
        test_features=torch.from_numpy(x_test).float(),
        test_labels=torch.from_numpy(y_test).long(),
        classes=classes,
        input_shape=(x.shape[1],),
    )
