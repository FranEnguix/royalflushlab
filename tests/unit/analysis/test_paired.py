from __future__ import annotations

import pytest

from royalflushlab.analysis.paired import compare_paired, paired_table, smallest_reachable_p

SEEDS = range(10)


def _values(offset: float) -> dict[int, float]:
    return {seed: 0.5 + 0.01 * seed + offset * (1 + 0.1 * seed) for seed in SEEDS}


def _compare(values: dict[str, dict[int, float]], references: list[str], *, lower: bool = False):
    return compare_paired(values, references=references, lower_is_better=lower, analysis_seed=1)


def test_consistent_gain_is_significant_despite_variation_between_seeds() -> None:
    (result,) = _compare({"col": _values(0.01), "fedavg": _values(0.0)}, ["col"])

    assert (result.wins, result.ties, result.losses) == (10, 0, 0)
    assert result.mean_difference == pytest.approx(0.0145)
    assert result.ci_low > 0
    assert result.p_value == pytest.approx(2 / 2**10)


def test_lower_loss_counts_as_a_win() -> None:
    (result,) = _compare({"col": _values(-0.01), "fedavg": _values(0.0)}, ["col"], lower=True)

    assert result.wins == 10
    assert result.mean_difference < 0


def test_two_references_are_compared_with_each_other_once() -> None:
    values = {"col": _values(0.01), "cowl": _values(0.02), "local": _values(0.0)}
    results = _compare(values, ["col", "cowl"])

    assert [(r.reference, r.other) for r in results] == [
        ("col", "cowl"),
        ("col", "local"),
        ("cowl", "local"),
    ]
    assert all(r.p_holm == pytest.approx(3 * 2 / 2**10) for r in results)


def test_only_shared_seeds_are_compared() -> None:
    values = {"col": {1: 0.5, 2: 0.6, 3: 0.7}, "fedavg": {2: 0.5, 3: 0.5}, "local": {9: 0.1}}
    (result,) = _compare(values, ["col"])

    assert (result.other, result.n_seeds) == ("fedavg", 2)


def test_table_warns_when_seeds_cannot_reach_significance() -> None:
    few = {
        name: {s: v for s, v in _values(o).items() if s < 3}
        for name, o in (("col", 1), ("local", 0))
    }
    comparisons = _compare(few, ["col"])
    assert smallest_reachable_p([c.n_seeds for c in comparisons]) == pytest.approx(0.25)
    table = paired_table(
        "cell",
        comparisons,
        metric_name="f1_macro",
        budget_name="message_count",
        measure="at_budget",
    )
    assert "Too few seeds" in table

    enough = _compare({"col": _values(0.1), "local": _values(0.0)}, ["col"])
    table = paired_table(
        "cell", enough, metric_name="f1_macro", budget_name="message_count", measure="at_budget"
    )
    assert "Too few seeds" not in table
