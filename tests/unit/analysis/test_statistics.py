from __future__ import annotations

import pytest

from royalflushlab.analysis.statistics import bootstrap_ci, paired_differences, summarize


def test_summarize_matches_hand_calculation() -> None:
    values = [1.0, 2.0, 3.0, 4.0, 5.0]
    summary = summarize(values, analysis_seed=42)
    assert summary.n == 5
    assert summary.mean == pytest.approx(3.0)
    assert summary.median == pytest.approx(3.0)
    assert summary.sd == pytest.approx(1.5811388300841898)


def test_summarize_n_equals_one_has_no_sd_but_has_ci() -> None:
    summary = summarize([7.0], analysis_seed=42)
    assert summary.n == 1
    assert summary.sd is None
    assert summary.mean == 7.0
    assert summary.ci_low == pytest.approx(7.0)
    assert summary.ci_high == pytest.approx(7.0)


def test_summarize_empty_raises() -> None:
    with pytest.raises(ValueError):
        summarize([], analysis_seed=1)


def test_bootstrap_ci_is_deterministic_given_same_seed() -> None:
    values = [0.1, 0.5, 0.9, 0.3, 0.7]
    ci_1 = bootstrap_ci(values, analysis_seed=123)
    ci_2 = bootstrap_ci(values, analysis_seed=123)
    assert ci_1 == ci_2


def test_bootstrap_ci_changes_with_different_seed() -> None:
    # A wide, non-uniform sample makes coincidental agreement between two
    # seeds' resampled percentiles vanishingly unlikely.
    values = [0.05, 0.12, 0.5, 0.61, 0.77, 0.83, 0.91, 0.34, 0.28, 0.66]
    ci_1 = bootstrap_ci(values, analysis_seed=1)
    ci_2 = bootstrap_ci(values, analysis_seed=2)
    assert ci_1 != ci_2


def test_bootstrap_ci_contains_the_mean_for_symmetric_data() -> None:
    values = [1.0, 2.0, 3.0, 4.0, 5.0]
    low, high = bootstrap_ci(values, analysis_seed=7)
    assert low <= 3.0 <= high


def test_bootstrap_ci_uses_10000_resamples_by_default() -> None:
    from royalflushlab.analysis.statistics import BOOTSTRAP_RESAMPLES

    assert BOOTSTRAP_RESAMPLES == 10_000


def test_paired_differences_only_shared_seeds() -> None:
    candidate = {1: 0.8, 2: 0.9, 3: 0.7}
    baseline = {1: 0.6, 2: 0.5}
    result = paired_differences(candidate, baseline)
    assert result == {1: pytest.approx(0.2), 2: pytest.approx(0.4)}
    assert 3 not in result


def test_paired_differences_empty_when_no_shared_seeds() -> None:
    assert paired_differences({1: 0.1}, {2: 0.2}) == {}
