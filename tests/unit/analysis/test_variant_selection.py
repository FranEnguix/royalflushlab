from __future__ import annotations

import json
from pathlib import Path

import pytest

from royalflushlab.analysis.variant_selection import (
    PARTNER_RULE,
    TUNING,
    VARIANT,
    RankedCandidate,
    Selection,
    SelectionError,
    comparison_members,
    rank_candidates,
    read_selection,
    write_selection,
)

SIM = json.dumps({"name": "sim_sacoal_kappa", "params": {"kappa": 0.5}})
DIS = json.dumps({"name": "dis_sacowal_kappa", "params": {"kappa": 0.5}})


def _rule(name: str, mean: float) -> RankedCandidate:
    return RankedCandidate({"name": name, "params": {}}, mean, 1.0, 2, {"sacoal": mean})


def _selection() -> Selection:
    return Selection(
        kind=VARIANT,
        project="p",
        budget_name="training_examples",
        seeds=(1, 2),
        rankings={
            "dry_bean__mlp4": {PARTNER_RULE: (_rule("sim_kappa", 0.9),)},
            "cifar10__cnn_small": {PARTNER_RULE: (_rule("dis_tau", 0.8),)},
        },
    )


def test_highest_mean_wins() -> None:
    scores = {
        SIM: {("iid", 1): 0.61, ("iid", 2): 0.61, ("iid", 3): 0.10},
        DIS: {("iid", 1): 0.60, ("iid", 2): 0.60, ("iid", 3): 0.90},
    }
    best, second = rank_candidates(scores)

    assert best.algorithm == json.loads(DIS)
    assert (best.mean_rank, second.mean_rank) == pytest.approx((5 / 3, 4 / 3))


def test_every_distribution_counts_the_same() -> None:
    scores = {
        SIM: {("iid", 1): 0.9, ("iid", 2): 0.9, ("iid", 3): 0.9, ("dirichlet", 1): 0.1},
        DIS: {("iid", 1): 0.7, ("iid", 2): 0.7, ("iid", 3): 0.7, ("dirichlet", 1): 0.5},
    }
    assert rank_candidates(scores)[0].algorithm == json.loads(DIS)


def test_candidates_must_share_every_block() -> None:
    with pytest.raises(SelectionError, match="same cells and seeds"):
        rank_candidates({SIM: {("iid", 1): 0.9}, DIS: {("iid", 1): 0.8, ("iid", 2): 0.8}})


def test_selection_survives_a_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "selection.json"
    write_selection(path, _selection())
    assert read_selection(path, kind=VARIANT) == _selection()
    with pytest.raises(SelectionError, match="not a tuning"):
        read_selection(path, kind=TUNING)


def test_each_workload_keeps_its_partner_rule_in_both_families() -> None:
    present = [
        "dis_sacoal_tau",
        "dis_sacowal_tau",
        "fedavg",
        "random_sacoal",
        "sim_sacoal_kappa",
        "sim_sacowal_kappa",
    ]
    selection = _selection()
    assert comparison_members(selection, "dry_bean__mlp4", present) == (
        "fedavg",
        "random_sacoal",
        "sim_sacoal_kappa",
        "sim_sacowal_kappa",
    )
    assert comparison_members(selection, "cifar10__cnn_small", present) == (
        "dis_sacoal_tau",
        "dis_sacowal_tau",
        "fedavg",
        "random_sacoal",
    )
    with pytest.raises(SelectionError, match="made no choice"):
        comparison_members(selection, "mnist__mlp4", present)


def test_unreadable_selection_is_reported(tmp_path: Path) -> None:
    with pytest.raises(SelectionError, match="not a readable selection"):
        read_selection(tmp_path / "missing.json", kind=VARIANT)
