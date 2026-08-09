from __future__ import annotations

import numpy as np
import pytest

from royalflushlab.config.schemas.distribution import DataDistributionConfig
from royalflushlab.data.partition import (
    MIN_TRAIN_SAMPLES_PER_AGENT,
    PartitionInfeasibleError,
    partition_agents,
)


def _agent_ids(n: int) -> list[str]:
    return [f"a{i + 1}" for i in range(n)]


def test_iid_partition_covers_every_sample_exactly_once() -> None:
    labels = np.array([i % 3 for i in range(300)])
    distribution = DataDistributionConfig(name="iid", alpha=None)
    splits = partition_agents(
        labels, num_agents=5, distribution=distribution, run_seed=1, agent_ids=_agent_ids(5)
    )
    all_indices = np.concatenate(
        [np.concatenate([s.train_indices, s.validation_indices]) for s in splits]
    )
    assert sorted(all_indices.tolist()) == list(range(300))


def test_iid_partition_no_train_validation_overlap_per_agent() -> None:
    labels = np.array([i % 4 for i in range(200)])
    distribution = DataDistributionConfig(name="iid", alpha=None)
    splits = partition_agents(
        labels, num_agents=4, distribution=distribution, run_seed=2, agent_ids=_agent_ids(4)
    )
    for split in splits:
        assert set(split.train_indices.tolist()).isdisjoint(set(split.validation_indices.tolist()))


def test_every_agent_meets_minimum_train_samples() -> None:
    labels = np.array([i % 3 for i in range(300)])
    distribution = DataDistributionConfig(name="dirichlet", alpha=0.5)
    splits = partition_agents(
        labels, num_agents=6, distribution=distribution, run_seed=3, agent_ids=_agent_ids(6)
    )
    for split in splits:
        assert split.train_indices.size >= MIN_TRAIN_SAMPLES_PER_AGENT


def test_partition_reproducible_from_seed() -> None:
    labels = np.array([i % 3 for i in range(300)])
    distribution = DataDistributionConfig(name="dirichlet", alpha=0.3)
    splits_1 = partition_agents(
        labels, num_agents=5, distribution=distribution, run_seed=42, agent_ids=_agent_ids(5)
    )
    splits_2 = partition_agents(
        labels, num_agents=5, distribution=distribution, run_seed=42, agent_ids=_agent_ids(5)
    )
    for s1, s2 in zip(splits_1, splits_2, strict=True):
        assert s1.train_indices.tolist() == s2.train_indices.tolist()
        assert s1.validation_indices.tolist() == s2.validation_indices.tolist()


def test_different_seed_changes_partition() -> None:
    labels = np.array([i % 3 for i in range(300)])
    distribution = DataDistributionConfig(name="dirichlet", alpha=0.3)
    splits_1 = partition_agents(
        labels, num_agents=5, distribution=distribution, run_seed=1, agent_ids=_agent_ids(5)
    )
    splits_2 = partition_agents(
        labels, num_agents=5, distribution=distribution, run_seed=2, agent_ids=_agent_ids(5)
    )
    assert any(
        s1.train_indices.tolist() != s2.train_indices.tolist()
        for s1, s2 in zip(splits_1, splits_2, strict=True)
    )


def test_infeasible_partition_raises_after_retries() -> None:
    labels = np.array([0, 1] * 5)  # only 10 samples total
    distribution = DataDistributionConfig(name="iid", alpha=None)
    with pytest.raises(PartitionInfeasibleError):
        partition_agents(
            labels, num_agents=5, distribution=distribution, run_seed=1, agent_ids=_agent_ids(5)
        )


def test_dirichlet_low_alpha_produces_skewed_partition() -> None:
    labels = np.array([0] * 500 + [1] * 500)
    distribution = DataDistributionConfig(name="dirichlet", alpha=0.05)
    splits = partition_agents(
        labels, num_agents=4, distribution=distribution, run_seed=10, agent_ids=_agent_ids(4)
    )
    sizes = [s.train_indices.size + s.validation_indices.size for s in splits]
    # Low alpha => strong label skew => noticeably unequal agent partition sizes.
    assert max(sizes) - min(sizes) > 20


def test_mismatched_agent_ids_length_raises() -> None:
    labels = np.array([0, 1, 0, 1] * 10)
    distribution = DataDistributionConfig(name="iid", alpha=None)
    with pytest.raises(ValueError):
        partition_agents(
            labels, num_agents=3, distribution=distribution, run_seed=1, agent_ids=["a1"]
        )
