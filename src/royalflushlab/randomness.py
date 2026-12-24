"""Deterministic, named RNG substreams derived from the run seed.

Every stochastic decision in Royal Flush Lab (dataset partitioning, model
initialization, data loading, topology variation, scheduler activation,
partner/coalition selection, ...) must draw from its own independent
substream so that unrelated subsystems never perturb each other's random
sequence merely by consuming a different number of draws. A substream is
identified by a ``path``: a tuple of string names and/or integers (for
example ``("partner_selection", "a3")``). The same run seed and the same
path always yield the same generator; different paths are statistically
independent by construction, via :class:`numpy.random.SeedSequence`
hierarchical spawning.
"""

from __future__ import annotations

import hashlib

import numpy as np


def _stable_key(component: str | int) -> int:
    """Deterministically map a path component to a spawn-key integer.

    Plain :func:`hash` is process-randomized for strings (``PYTHONHASHSEED``)
    and therefore unusable for reproducibility; this uses a fixed-digest hash
    instead.
    """
    if isinstance(component, int) and not isinstance(component, bool):
        return component
    digest = hashlib.sha256(str(component).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def substream(run_seed: int, *path: str | int) -> np.random.Generator:
    """Derive a deterministic, independent RNG substream.

    Args:
        run_seed: The run's base seed (the sole persisted seed for a run).
        *path: One or more names/indices identifying this substream, for
            example ``substream(seed, "partner_selection", "a3")``.

    Returns:
        A :class:`numpy.random.Generator` that is fully determined by
        ``(run_seed, path)`` and independent of every other named substream.
    """
    if not path:
        raise ValueError("substream() requires at least one path component.")
    keys = tuple(_stable_key(component) for component in path)
    seed_sequence = np.random.SeedSequence(entropy=run_seed, spawn_key=keys)
    return np.random.default_rng(seed_sequence)


# Canonical substream names, documented here so every caller uses the same
# path prefix for the same purpose instead of ad hoc strings.
DATA_PARTITION = "data_partition"
GLOBAL_SPLIT = "global_split"
MODEL_INIT = "model_init"
DATA_LOADER = "data_loader"
TOPOLOGY_VARIATION = "topology_variation"
TOPOLOGY_PER_RUN_SEED = "topology_per_run_seed"
SCHEDULER = "scheduler"
PARTNER_SELECTION = "partner_selection"
COALITION_SELECTION = "coalition_selection"
EXCHANGE_DECISION = "exchange_decision"


def global_split_rng(run_seed: int) -> np.random.Generator:
    """Substream for the initial stratified global train/validation-vs-test split
    (datasets without a built-in train/test split, e.g. Dry Bean)."""
    return substream(run_seed, GLOBAL_SPLIT)


def data_partition_rng(run_seed: int, attempt: int = 0) -> np.random.Generator:
    """Substream for agent data partitioning, one per retry attempt."""
    return substream(run_seed, DATA_PARTITION, attempt)


def model_init_rng(run_seed: int, owner_id: str) -> np.random.Generator:
    """Substream for one model owner's parameter initialization."""
    return substream(run_seed, MODEL_INIT, owner_id)


def data_loader_rng(run_seed: int, owner_id: str, *extra: str | int) -> np.random.Generator:
    """Substream for one model owner's mini-batch shuffling.

    ``extra`` (for example a local-training call index) lets each call get
    its own independent draw while remaining fully reproducible from the
    run seed.
    """
    return substream(run_seed, DATA_LOADER, owner_id, *extra)


def scheduler_rng(run_seed: int) -> np.random.Generator:
    """Substream for the discrete-event scheduler's agent-activation draws."""
    return substream(run_seed, SCHEDULER)


def partner_selection_rng(run_seed: int, agent_id: str) -> np.random.Generator:
    """Substream for one agent's own partner-selection draws."""
    return substream(run_seed, PARTNER_SELECTION, agent_id)


def coalition_selection_rng(run_seed: int, agent_id: str) -> np.random.Generator:
    """Substream for one agent's coalition-biased partner draws."""
    return substream(run_seed, COALITION_SELECTION, agent_id)


def exchange_decision_rng(run_seed: int, agent_id: str) -> np.random.Generator:
    """Substream for one agent's draws on whether to exchange with its partner."""
    return substream(run_seed, EXCHANGE_DECISION, agent_id)


def topology_per_run_seed(run_seed: int, base_topology_seed: int) -> int:
    """Deterministic per-run topology seed for ``seed_policy: per_run``.

    Derived from both the run seed and the grid's fixed base topology seed,
    per design_decisions.md item 12.
    """
    rng = substream(run_seed, TOPOLOGY_PER_RUN_SEED, base_topology_seed)
    return int(rng.integers(0, 2**31 - 1))
