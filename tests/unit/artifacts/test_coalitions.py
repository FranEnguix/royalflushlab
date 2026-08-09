from __future__ import annotations

from royalflushlab.artifacts.coalitions import coalition_change_type


def test_first_snapshot_is_initial() -> None:
    assert coalition_change_type(previous=None, intra=["a2"], out=["a3"]) == "initial"


def test_no_change_returns_none() -> None:
    previous = (["a2"], ["a3"])
    assert coalition_change_type(previous=previous, intra=["a2"], out=["a3"]) is None


def test_only_intra_changed() -> None:
    previous = (["a2"], ["a3"])
    assert coalition_change_type(previous=previous, intra=["a4"], out=["a3"]) == "intra_changed"


def test_only_out_changed() -> None:
    previous = (["a2"], ["a3"])
    assert coalition_change_type(previous=previous, intra=["a2"], out=["a4"]) == "out_changed"


def test_both_changed() -> None:
    previous = (["a2"], ["a3"])
    assert coalition_change_type(previous=previous, intra=["a4"], out=["a5"]) == "both_changed"


def test_set_equality_ignores_order() -> None:
    previous = (["a2", "a4"], ["a3"])
    assert coalition_change_type(previous=previous, intra=["a4", "a2"], out=["a3"]) is None
