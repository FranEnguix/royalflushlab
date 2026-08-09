"""Deterministic run-level statistics: mean, sample SD, median, bootstrap CI.

The independent statistical unit is one run seed (design doc, "Unit of
analysis"). All randomness (bootstrap resampling) is deterministic given an
explicit ``analysis_seed``.
"""

from __future__ import annotations

import statistics as pystats
from dataclasses import dataclass

import numpy as np

BOOTSTRAP_RESAMPLES = 10_000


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
