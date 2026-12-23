"""Deterministic run-level statistics: mean, sample SD, median, bootstrap CI.

The independent statistical unit is one run seed (design doc, "Unit of
analysis"). All randomness (bootstrap resampling) is deterministic given an
explicit ``analysis_seed``.
"""

from __future__ import annotations

import statistics as pystats
from dataclasses import dataclass

import numpy as np
from scipy.stats import PermutationMethod, rankdata, wilcoxon

BOOTSTRAP_RESAMPLES = 10_000
EXACT_SIGN_ASSIGNMENTS = 2**16
DIFFERENCE_DECIMALS = 12
"""Differences are rounded so that floating-point noise is neither a win nor a broken tie."""


@dataclass(frozen=True)
class Summary:
    n: int
    mean: float
    sd: float | None
    median: float
    ci_low: float | None
    ci_high: float | None


def bootstrap_ci(
    values: list[float],
    *,
    analysis_seed: int,
    resamples: int = BOOTSTRAP_RESAMPLES,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Deterministic percentile-bootstrap CI for the mean of ``values``."""
    if not values:
        raise ValueError("values must be non-empty.")
    rng = np.random.default_rng(analysis_seed)
    arr = np.asarray(values, dtype=float)
    n = len(arr)
    indices = rng.integers(0, n, size=(resamples, n))
    resample_means = arr[indices].mean(axis=1)
    low = float(np.percentile(resample_means, 100 * alpha / 2))
    high = float(np.percentile(resample_means, 100 * (1 - alpha / 2)))
    return low, high


def summarize(values: list[float], *, analysis_seed: int) -> Summary:
    """Summarize one metric's run-level values (design doc, statistical summaries)."""
    if not values:
        raise ValueError("values must be non-empty.")
    n = len(values)
    mean = pystats.mean(values)
    sd = pystats.stdev(values) if n >= 2 else None
    median = pystats.median(values)
    ci_low, ci_high = bootstrap_ci(values, analysis_seed=analysis_seed)
    return Summary(n=n, mean=mean, sd=sd, median=median, ci_low=ci_low, ci_high=ci_high)


def paired_differences(candidate: dict[int, float], baseline: dict[int, float]) -> dict[int, float]:
    """Per-shared-seed ``candidate - baseline`` differences (design doc, "paired differences")."""
    shared_seeds = set(candidate) & set(baseline)
    return {seed: candidate[seed] - baseline[seed] for seed in shared_seeds}


def paired_wilcoxon(differences: list[float]) -> float:
    """Two-sided exact Wilcoxon signed-rank p-value; zero differences are dropped.

    Ties make scipy's tabulated distribution wrong, so those cases enumerate
    every sign assignment instead. Beyond ``EXACT_SIGN_ASSIGNMENTS`` that
    enumeration becomes a seeded random sample.
    """
    if not differences:
        raise ValueError("differences must be non-empty.")
    nonzero = [d for d in np.round(differences, DIFFERENCE_DECIMALS) if d != 0]
    if not nonzero:
        return 1.0
    has_ties = len(np.unique(np.abs(nonzero))) < len(nonzero)
    method = (
        PermutationMethod(n_resamples=EXACT_SIGN_ASSIGNMENTS, rng=np.random.default_rng(0))
        if has_ties
        else "auto"
    )
    return float(wilcoxon(nonzero, method=method).pvalue)


def rank_biserial(differences: list[float]) -> float:
    """Matched-pairs rank-biserial correlation, the effect size that goes with
    the Wilcoxon test: 1 when every difference is positive, -1 when every one
    is negative, 0 when they balance."""
    nonzero = np.array([d for d in np.round(differences, DIFFERENCE_DECIMALS) if d != 0])
    if nonzero.size == 0:
        return 0.0
    ranks = rankdata(np.abs(nonzero))
    return float((ranks * np.sign(nonzero)).sum() / ranks.sum())


def holm_adjust(p_values: list[float]) -> list[float]:
    """Holm step-down adjusted p-values, in the input order."""
    m = len(p_values)
    adjusted = [0.0] * m
    running_max = 0.0
    for step, index in enumerate(sorted(range(m), key=lambda i: p_values[i])):
        running_max = max(running_max, min(1.0, (m - step) * p_values[index]))
        adjusted[index] = running_max
    return adjusted
