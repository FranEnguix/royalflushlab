"""Deterministic IID and Dirichlet agent partitioning with a minimum-samples retry.

Partitioning assigns each agent a set of indices into the trainable pool,
then carves off roughly 10% of each agent's own assignment as local
validation data. If any agent's resulting train slice would have fewer than
10 samples, the whole partition is retried deterministically (a fresh draw
from the same substream family) up to a fixed attempt cap.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from royalflushlab.config.schemas.distribution import DataDistributionConfig
from royalflushlab.randomness import data_partition_rng

MIN_TRAIN_SAMPLES_PER_AGENT = 10
MAX_PARTITION_ATTEMPTS = 100
VALIDATION_FRACTION = 0.1


@dataclass(frozen=True)
class AgentSplit:
    agent_id: str
    train_indices: np.ndarray
    validation_indices: np.ndarray


class PartitionInfeasibleError(RuntimeError):
    """Raised when no partition attempt yields >= 10 training samples per agent."""


def _partition_iid(num_samples: int, num_agents: int, rng: np.random.Generator) -> list[np.ndarray]:
    indices = np.arange(num_samples)
    rng.shuffle(indices)
    return [np.array(chunk) for chunk in np.array_split(indices, num_agents)]


def _partition_dirichlet(
    labels: np.ndarray, num_agents: int, alpha: float, rng: np.random.Generator
) -> list[np.ndarray]:
    num_classes = int(labels.max()) + 1
    agent_indices: list[list[int]] = [[] for _ in range(num_agents)]
    for class_id in range(num_classes):
        class_idx = np.where(labels == class_id)[0]
        if class_idx.size == 0:
            continue
        rng.shuffle(class_idx)
        proportions = rng.dirichlet(alpha=[alpha] * num_agents)
        split_points = (np.cumsum(proportions) * class_idx.size).astype(int)[:-1]
        for agent_id, chunk in enumerate(np.split(class_idx, split_points)):
            agent_indices[agent_id].extend(chunk.tolist())
    return [np.array(sorted(idx), dtype=np.int64) for idx in agent_indices]


def partition_agents(
    labels: np.ndarray,
    *,
    num_agents: int,
    distribution: DataDistributionConfig,
    run_seed: int,
    agent_ids: list[str],
) -> list[AgentSplit]:
    """Partition ``labels`` (by index) across agents, retrying until feasible.

    Raises:
        PartitionInfeasibleError: if no attempt (up to
            :data:`MAX_PARTITION_ATTEMPTS`) gives every agent at least
            :data:`MIN_TRAIN_SAMPLES_PER_AGENT` training samples.
    """
    if len(agent_ids) != num_agents:
        raise ValueError("agent_ids must have exactly num_agents entries.")

    for attempt in range(MAX_PARTITION_ATTEMPTS):
        rng = data_partition_rng(run_seed, attempt)
        if distribution.name == "iid":
            raw_indices = _partition_iid(len(labels), num_agents, rng)
        elif distribution.name == "dirichlet":
            assert distribution.alpha is not None
            raw_indices = _partition_dirichlet(labels, num_agents, distribution.alpha, rng)
        else:  # pragma: no cover - schema already restricts distribution.name
            raise ValueError(f"Unknown data distribution '{distribution.name}'.")

        splits: list[AgentSplit] = []
        feasible = True
        for agent_id, idx in zip(agent_ids, raw_indices, strict=True):
            idx = np.array(idx, dtype=np.int64)
            rng.shuffle(idx)
            num_val = round(idx.size * VALIDATION_FRACTION) if idx.size > 0 else 0
            num_val = max(num_val, 1) if idx.size > 0 else 0
            val_idx = idx[:num_val]
            train_idx = idx[num_val:]
            if train_idx.size < MIN_TRAIN_SAMPLES_PER_AGENT:
                feasible = False
                break
            splits.append(
                AgentSplit(agent_id=agent_id, train_indices=train_idx, validation_indices=val_idx)
            )
        if feasible:
            return splits

    raise PartitionInfeasibleError(
        f"Could not partition data so that every agent has at least "
        f"{MIN_TRAIN_SAMPLES_PER_AGENT} training samples after {MAX_PARTITION_ATTEMPTS} "
        f"deterministic attempts (num_agents={num_agents}, num_samples={len(labels)})."
    )
