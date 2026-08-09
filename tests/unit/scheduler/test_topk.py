from __future__ import annotations

from royalflushlab.scheduler.topk import top_k


def test_top_k_selects_highest_scores() -> None:
    scores = {"a1": 0.1, "a2": 0.9, "a3": 0.5, "a4": 0.7}
    assert top_k(["a1", "a2", "a3", "a4"], scores, 2) == ["a2", "a4"]


def test_top_k_ties_broken_by_agent_id_ascending() -> None:
    scores = {"a3": 0.5, "a1": 0.5, "a2": 0.5}
    assert top_k(["a3", "a1", "a2"], scores, 2) == ["a1", "a2"]


def test_top_k_zero_returns_empty() -> None:
    scores = {"a1": 0.5}
    assert top_k(["a1"], scores, 0) == []


def test_top_k_larger_than_candidates_returns_all_sorted() -> None:
    scores = {"a1": 0.2, "a2": 0.8}
    assert top_k(["a1", "a2"], scores, 5) == ["a2", "a1"]
