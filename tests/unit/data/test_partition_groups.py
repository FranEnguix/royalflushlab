from __future__ import annotations

import numpy as np
import pytest

from royalflushlab.config.errors import ConfigValidationError
from royalflushlab.config.schemas.distribution import DataDistributionConfig
from royalflushlab.data.partition import PartitionInfeasibleError, partition_agents

LABELS = np.array([i % 4 for i in range(4000)])


def _shares(num_agents: int, *, seed: int = 1, share: float = 0.9) -> np.ndarray:
    """Label shares, one row per agent."""
    distribution = DataDistributionConfig("groups", None, num_groups=2, majority_share=share)
    splits = partition_agents(
        LABELS,
        num_agents=num_agents,
        distribution=distribution,
        run_seed=seed,
        agent_ids=[f"a{i + 1}" for i in range(num_agents)],
    )
    indices = [np.concatenate([s.train_indices, s.validation_indices]) for s in splits]
    assert sorted(np.concatenate(indices).tolist()) == list(range(len(LABELS)))
    return np.stack([np.bincount(LABELS[i], minlength=4) / i.size for i in indices])


def test_agents_of_a_group_share_a_label_mix_that_other_agents_do_not() -> None:
    shares = _shares(8)
    distances = 0.5 * np.abs(shares[:, None] - shares[None, :]).sum(axis=2)
    alike = distances < 0.4
    assert (alike.sum(axis=1) == 4).all()  # two groups of four agents
    assert distances[alike].max() < 0.05
    assert distances[~alike].min() == pytest.approx(0.8, abs=0.05)


def test_groups_do_not_follow_the_order_of_the_agents() -> None:
    first_groups = set()
    for seed in range(8):
        shares = _shares(8, seed=seed)
        distances = 0.5 * np.abs(shares - shares[0]).sum(axis=1)
        first_groups.add(tuple(np.flatnonzero(distances < 0.4)))
    assert len(first_groups) > 1


def test_a_single_owner_gets_every_sample() -> None:
    assert _shares(1)[0] == pytest.approx([0.25] * 4)


def test_more_groups_than_classes_is_infeasible() -> None:
    distribution = DataDistributionConfig("groups", None, num_groups=5, majority_share=0.9)
    with pytest.raises(PartitionInfeasibleError, match="classes"):
        partition_agents(
            LABELS,
            num_agents=8,
            distribution=distribution,
            run_seed=1,
            agent_ids=[f"a{i + 1}" for i in range(8)],
        )


def test_groups_schema_round_trip_and_limits() -> None:
    raw = {"name": "groups", "num_groups": 2, "majority_share": 0.9}
    assert DataDistributionConfig.from_dict(raw).to_dict() == raw
    for bad in ({"num_groups": 1}, {"majority_share": 0.5}, {"majority_share": 1.1}):
        with pytest.raises(ConfigValidationError):
            DataDistributionConfig.from_dict({**raw, **bad})
