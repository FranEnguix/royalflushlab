"""Reads one run's energy and CO2 from ``common/computer_metrics.csv``."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from royalflushlab.analysis.csv_reader import read_csv
from royalflushlab.artifacts.computer_metrics import GRAMS_PER_KG
from royalflushlab.artifacts.energy_meter import JOULES_PER_KWH

MG_PER_KG = 1_000_000.0
UNRECORDED_SOURCE = "codecarbon (method not recorded)"
"""Results written before ``energy_source`` existed."""
INTENSITY_DIGITS = 6
"""Older results stored a rate computed by division, which is not exactly
equal from run to run."""


@dataclass(frozen=True)
class RunEnergy:
    joules: float | None = None
    source: str | None = None
    emissions_mg: float | None = None
    carbon_intensity_g_per_kwh: float | None = None


def read_run_energy(run_dir: Path) -> RunEnergy:
    computer_metrics = read_csv(run_dir / "common" / "computer_metrics.csv")
    if computer_metrics.empty:
        return RunEnergy()
    row = computer_metrics.iloc[0]
    if pd.isna(row.get("energy_kwh")):
        return RunEnergy()
    source = row.get("energy_source")
    emissions = row.get("emissions_kgco2eq")
    rate = row.get("emissions_rate_kgco2eq_per_kwh")
    return RunEnergy(
        joules=float(row["energy_kwh"]) * JOULES_PER_KWH,
        source=UNRECORDED_SOURCE if pd.isna(source) else str(source),
        emissions_mg=None if pd.isna(emissions) else float(emissions) * MG_PER_KG,
        carbon_intensity_g_per_kwh=(
            None if pd.isna(rate) else round(float(rate) * GRAMS_PER_KG, INTENSITY_DIGITS)
        ),
    )
