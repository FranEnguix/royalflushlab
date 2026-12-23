"""Reads the energy and CO2 of one run's algorithm."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from royalflushlab.analysis.csv_reader import read_csv
from royalflushlab.artifacts.computer_metrics import GRAMS_PER_KG, emissions_kgco2eq
from royalflushlab.artifacts.energy_meter import JOULES_PER_KWH

MG_PER_KG = 1_000_000.0
INTENSITY_DIGITS = 6
"""Hides the rounding error of storing the intensity in kg."""


@dataclass(frozen=True)
class RunEnergy:
    joules: float | None = None
    source: str | None = None
    emissions_mg: float | None = None
    carbon_intensity_g_per_kwh: float | None = None


def read_run_energy(run_dir: Path, *, joules: float | None = None) -> RunEnergy:
    """The algorithm's own energy: evaluation and other measuring is excluded.

    ``joules`` is the energy at a checkpoint; without it, the whole run's is
    used. Results that recorded only the total of the run and its measuring
    are treated as having no energy, because that total is not comparable.
    """
    computer_metrics = read_csv(run_dir / "common" / "computer_metrics.csv")
    if computer_metrics.empty:
        return RunEnergy()
    row = computer_metrics.iloc[0]
    source = row.get("energy_source")
    whole_run_kwh = row.get("algorithm_energy_kwh")
    if pd.isna(source) or pd.isna(whole_run_kwh):
        return RunEnergy()
    if joules is None:
        joules = float(whole_run_kwh) * JOULES_PER_KWH
    rate = row.get("emissions_rate_kgco2eq_per_kwh")
    if pd.isna(rate):
        return RunEnergy(joules=joules, source=str(source))
    intensity = round(float(rate) * GRAMS_PER_KG, INTENSITY_DIGITS)
    return RunEnergy(
        joules=joules,
        source=str(source),
        emissions_mg=emissions_kgco2eq(joules, carbon_intensity_g_per_kwh=intensity) * MG_PER_KG,
        carbon_intensity_g_per_kwh=intensity,
    )
