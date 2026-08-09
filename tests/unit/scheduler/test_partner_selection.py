from __future__ import annotations

import pytest

from royalflushlab.randomness import partner_selection_rng
from royalflushlab.scheduler.partner_selection import sample_coalition_biased, sample_uniform


def test_sample_uniform_only_returns_candidates() -> None:
    rng = partner_selection_rng(1, "a1")
    candidates = ["a2", "a3", "a4"]
    for _ in range(30):
        assert sample_uniform(rng, candidates) in candidates


def test_sample_uniform_empty_raises() -> None:
    rng = partner_selection_rng(1, "a1")
    with pytest.raises(ValueError):
        sample_uniform(rng, [])


def test_sample_uniform_deterministic_given_same_rng_state() -> None:
    candidates = ["a1", "a2", "a3"]
    seq_1 = [sample_uniform(partner_selection_rng(1, "a1"), candidates) for _ in range(20)]
    seq_2 = [sample_uniform(partner_selection_rng(1, "a1"), candidates) for _ in range(20)]
    assert seq_1 == seq_2


def test_coalition_biased_degenerate_empty_out_uses_intra_only() -> None:
    rng = partner_selection_rng(1, "a1")
    for _ in range(20):
        result = sample_coalition_biased(rng, intra=["a2", "a3"], out=[], p_in=0.8)
        assert result in {"a2", "a3"}


def test_coalition_biased_degenerate_empty_intra_uses_out_only() -> None:
    rng = partner_selection_rng(1, "a1")
    for _ in range(20):
        result = sample_coalition_biased(rng, intra=[], out=["a4", "a5"], p_in=0.8)
        assert result in {"a4", "a5"}


def test_coalition_biased_both_empty_raises() -> None:
    rng = partner_selection_rng(1, "a1")
    with pytest.raises(ValueError):
        sample_coalition_biased(rng, intra=[], out=[], p_in=0.8)


def test_coalition_biased_respects_intra_probability_statistically() -> None:
    rng = partner_selection_rng(123, "a1")
    intra = ["a2"]
    out = ["a3"]
    draws = [sample_coalition_biased(rng, intra=intra, out=out, p_in=0.9) for _ in range(2000)]
    intra_fraction = draws.count("a2") / len(draws)
    assert 0.85 < intra_fraction < 0.95


def test_coalition_biased_p_in_zero_never_selects_intra() -> None:
    rng = partner_selection_rng(1, "a1")
    draws = [
        sample_coalition_biased(rng, intra=["a2"], out=["a3", "a4"], p_in=0.0) for _ in range(200)
    ]
    assert "a2" not in draws


def test_coalition_biased_p_in_one_always_selects_intra() -> None:
    rng = partner_selection_rng(1, "a1")
    draws = [
        sample_coalition_biased(rng, intra=["a2"], out=["a3", "a4"], p_in=1.0) for _ in range(200)
    ]
    assert set(draws) == {"a2"}
