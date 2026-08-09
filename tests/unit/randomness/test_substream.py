from __future__ import annotations

import numpy as np

from royalflushlab.randomness import (
    coalition_selection_rng,
    data_loader_rng,
    data_partition_rng,
    model_init_rng,
    partner_selection_rng,
    scheduler_rng,
    substream,
    topology_per_run_seed,
)


def test_same_seed_and_path_is_deterministic() -> None:
    a = substream(42, "foo", "bar")
    b = substream(42, "foo", "bar")
    assert a.random(10).tolist() == b.random(10).tolist()


def test_different_paths_are_independent() -> None:
    a = substream(42, "foo")
    b = substream(42, "bar")
    assert a.random(20).tolist() != b.random(20).tolist()


def test_different_seeds_change_the_stream() -> None:
    a = substream(42, "foo")
    b = substream(43, "foo")
    assert a.random(20).tolist() != b.random(20).tolist()


def test_int_and_str_path_components_both_work() -> None:
    a = substream(1, "data_partition", 0)
    b = substream(1, "data_partition", 1)
    assert a.random(5).tolist() != b.random(5).tolist()


def test_named_wrappers_are_independent_of_each_other() -> None:
    seed = 7
    streams = [
        data_partition_rng(seed).random(5).tolist(),
        model_init_rng(seed, "a1").random(5).tolist(),
        data_loader_rng(seed, "a1").random(5).tolist(),
        scheduler_rng(seed).random(5).tolist(),
        partner_selection_rng(seed, "a1").random(5).tolist(),
        coalition_selection_rng(seed, "a1").random(5).tolist(),
    ]
    # No two named substreams should produce identical draws.
    for i in range(len(streams)):
        for j in range(i + 1, len(streams)):
            assert streams[i] != streams[j]


def test_named_wrappers_are_agent_specific() -> None:
    seed = 7
    a1 = model_init_rng(seed, "a1").random(5).tolist()
    a2 = model_init_rng(seed, "a2").random(5).tolist()
    assert a1 != a2


def test_named_wrappers_are_reproducible() -> None:
    seed = 7
    first = partner_selection_rng(seed, "a3").random(5).tolist()
    second = partner_selection_rng(seed, "a3").random(5).tolist()
    assert first == second


def test_empty_path_raises() -> None:
    import pytest

    with pytest.raises(ValueError):
        substream(1)


def test_topology_per_run_seed_deterministic_and_seed_sensitive() -> None:
    seed_a = topology_per_run_seed(run_seed=42, base_topology_seed=100)
    seed_a_again = topology_per_run_seed(run_seed=42, base_topology_seed=100)
    seed_b = topology_per_run_seed(run_seed=43, base_topology_seed=100)
    assert seed_a == seed_a_again
    assert seed_a != seed_b
    assert isinstance(seed_a, int)


def test_generator_type() -> None:
    assert isinstance(substream(1, "x"), np.random.Generator)
