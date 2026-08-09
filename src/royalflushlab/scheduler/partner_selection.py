"""Deterministic neighbor/partner sampling shared by every algorithm family.

All sampling here is over a *sorted* candidate list before drawing from the
RNG, so the same logical candidate set (regardless of set/dict iteration
order) always yields the same draw for a given RNG state — the documented
tie-breaking rule referenced throughout ``algorithms.tex``.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def sample_uniform(rng: np.random.Generator, candidates: Sequence[str]) -> str:
    """Sample one candidate uniformly at random (deterministic tie-break by sort)."""
    ordered = sorted(candidates)
    if not ordered:
        raise ValueError("No candidates to sample from.")
    index = int(rng.integers(0, len(ordered)))
    return ordered[index]


def sample_coalition_biased(
    rng: np.random.Generator,
    *,
    intra: Sequence[str],
    out: Sequence[str],
    p_in: float,
) -> str:
    """Sample a partner under the SACoaL/SACowaL coalition-biased policy.

    Implements pi_i(a_j) = p_in / |I_i| for a_j in I_i, (1 - p_in) / |O_i|
    for a_j in O_i (algorithms.tex), by first drawing which side to sample
    from with probability ``p_in`` (intra) / ``1 - p_in`` (out), then
    sampling uniformly within that side. For a degenerate partition with one
    empty set, sampling is uniform over the non-empty set.
    """
    intra_ordered = sorted(intra)
    out_ordered = sorted(out)
    if not intra_ordered and not out_ordered:
        raise ValueError("Both intra- and out-of-coalition sets are empty.")
    if not intra_ordered:
        return sample_uniform(rng, out_ordered)
    if not out_ordered:
        return sample_uniform(rng, intra_ordered)

    if rng.random() < p_in:
        return sample_uniform(rng, intra_ordered)
    return sample_uniform(rng, out_ordered)
