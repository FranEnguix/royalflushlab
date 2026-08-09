from __future__ import annotations

import pytest

from royalflushlab.algorithms._coalition_common import (
    orientation_scores,
    threshold_coalition,
    topk_coalition,
)


def test_topk_coalition_size_matches_ceil_kappa_times_degree() -> None:
    cache = {"a2": 0.9, "a3": 0.1, "a4": 0.5, "a5": 0.7}
    intra, out = topk_coalition(["a2", "a3", "a4", "a5"], cache, kappa=0.5)
    assert len(intra) == 2  # ceil(0.5 * 4) = 2
    assert set(intra) == {"a2", "a5"}  # two highest scores
    assert set(out) == {"a3", "a4"}


def test_topk_coalition_kappa_one_includes_everyone() -> None:
    cache = {"a2": 0.1, "a3": 0.2}
    intra, out = topk_coalition(["a2", "a3"], cache, kappa=1.0)
    assert set(intra) == {"a2", "a3"}
    assert out == []


def test_threshold_coalition_includes_scores_at_or_above_tau() -> None:
    cache = {"a2": 0.8, "a3": 0.5, "a4": 0.3}
    intra, out = threshold_coalition(["a2", "a3", "a4"], cache, tau=0.5)
    assert set(intra) == {"a2", "a3"}
    assert set(out) == {"a4"}


def test_threshold_coalition_tau_zero_includes_everyone() -> None:
    cache = {"a2": 0.0, "a3": 0.5}
    intra, out = threshold_coalition(["a2", "a3"], cache, tau=0.0)
    assert set(intra) == {"a2", "a3"}
    assert out == []


def test_threshold_coalition_tau_one_only_max_compatibility() -> None:
    cache = {"a2": 1.0, "a3": 0.9999}
    intra, out = threshold_coalition(["a2", "a3"], cache, tau=1.0)
    assert intra == ["a2"]
    assert out == ["a3"]


def test_orientation_scores_sim_is_identity() -> None:
    cache = {"a2": 0.9, "a3": 0.1}
    assert orientation_scores(cache, "sim") == cache


def test_orientation_scores_dis_is_one_minus_sigma() -> None:
    cache = {"a2": 0.9, "a3": 0.1, "a4": 0.0, "a5": 1.0}
    expected = {"a2": 0.1, "a3": 0.9, "a4": 1.0, "a5": 0.0}
    assert orientation_scores(cache, "dis") == pytest.approx(expected)


def test_dis_topk_selects_least_compatible_neighbors() -> None:
    # Sim would pick the two highest-sigma neighbors (a2, a5); Dis must pick
    # the two lowest-sigma (i.e. most dissimilar) neighbors instead.
    cache = {"a2": 0.9, "a3": 0.1, "a4": 0.5, "a5": 0.7}
    scores = orientation_scores(cache, "dis")
    intra, out = topk_coalition(["a2", "a3", "a4", "a5"], scores, kappa=0.5)
    assert set(intra) == {"a3", "a4"}  # two lowest sigma: 0.1, 0.5
    assert set(out) == {"a2", "a5"}


def test_dis_threshold_is_equivalent_to_sigma_leq_one_minus_tau() -> None:
    tau = 0.7
    cache = {"a2": 0.35, "a3": 0.25, "a4": 0.31}
    scores = orientation_scores(cache, "dis")
    intra, out = threshold_coalition(["a2", "a3", "a4"], scores, tau)
    # sigma <= 1 - tau == 0.3: a3 (0.25) qualifies, a2/a4 (0.35/0.31) do not.
    assert set(intra) == {"a3"}
    assert set(out) == {"a2", "a4"}
