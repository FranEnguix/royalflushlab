"""Deterministic TopK coalition selection (SACoaL-kappa / SACowaL-kappa)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence


def top_k(candidates: Sequence[str], scores: Mapping[str, float], k: int) -> list[str]:
    """Return the ``k`` candidates with the largest score.

    Ties are broken deterministically by ascending agent identifier, per
    ``algorithms.tex``'s definition of ``TopK(S, v, K)``.
    """
    if k < 0:
        raise ValueError("k must be non-negative.")
    ordered = sorted(candidates, key=lambda agent_id: (-scores[agent_id], agent_id))
    return ordered[:k]
