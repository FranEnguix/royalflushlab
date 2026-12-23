from __future__ import annotations

import json
from pathlib import Path

import pytest

from royalflushlab.analysis.variant_selection import (
    RankedCandidate,
    Selection,
    SelectionError,
    final_comparison_members,
    rank_candidates,
    read_selection,
    write_selection,
)

SIM = json.dumps({"name": "sim_sacoal_kappa", "params": {"kappa": 0.5}})
DIS = json.dumps({"name": "dis_sacoal_kappa", "params": {"kappa": 0.5}})


def test_winning_more_blocks_beats_one_large_win() -> None:
    scores = {
        SIM: {("iid", 1): 0.61, ("iid", 2): 0.61, ("iid", 3): 0.10},
        DIS: {("iid", 1): 0.60, ("iid", 2): 0.60, ("iid", 3): 0.90},
    }
    best, second = rank_candidates(scores)

    assert best.algorithm == json.loads(SIM)
    assert (best.mean_rank, second.mean_rank) == pytest.approx((4 / 3, 5 / 3))


def test_equal_ranks_go_to_the_higher_mean() -> None:
    scores = {
        SIM: {("iid", 1): 0.9, ("dirichlet", 1): 0.5},
        DIS: {("iid", 1): 0.8, ("dirichlet", 1): 0.7},
    }
    assert rank_candidates(scores)[0].algorithm == json.loads(DIS)


def test_candidates_must_share_every_block() -> None:
    with pytest.raises(SelectionError, match="same cells and seeds"):
        rank_candidates({SIM: {("iid", 1): 0.9}, DIS: {("iid", 1): 0.8, ("iid", 2): 0.8}})


def test_selection_survives_a_round_trip(tmp_path: Path) -> None:
    selection = Selection(
        project="p",
        budget_name="training_examples",
        seeds=(1, 2),
        ranking_by_family={"sacoal": (RankedCandidate(json.loads(SIM), 1.0, 0.9, 2),)},
    )
    write_selection(tmp_path / "selection.json", selection)

    assert read_selection(tmp_path / "selection.json") == selection
    assert final_comparison_members(
        selection, ["dis_sacoal_tau", "fedavg", "sim_sacoal_kappa", "sim_sacowal_tau"]
    ) == ("fedavg", "sim_sacoal_kappa", "sim_sacowal_tau")


def test_unreadable_selection_is_reported(tmp_path: Path) -> None:
    with pytest.raises(SelectionError, match="not a readable selection"):
        read_selection(tmp_path / "missing.json")
