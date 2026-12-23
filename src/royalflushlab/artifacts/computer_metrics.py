"""`common/computer_metrics.csv`: wall-clock duration, energy, and emissions.

CO2 is the measured energy times the grid's ``carbon_intensity_g_per_kwh``.
Energy failures never fail a run: they are logged and mapped to the documented
``tracking_status`` values, per design_decisions.md item 14. Exposed as plain
start/stop functions (rather than a context manager) so the caller can start
tracking before, and stop it inside the `finally` of, an existing try/finally
block without having to restructure that block's indentation.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from royalflushlab.artifacts.csv_io import write_csv
from royalflushlab.artifacts.energy_meter import (
    JOULES_PER_KWH,
    AlgorithmEnergy,
    EnergyMeter,
    EnergyReading,
    create_energy_meter,
)

logger = logging.getLogger(__name__)

GRAMS_PER_KG = 1000.0

FIELDNAMES = [
    "run_id",
    "tracking_status",
    "started_at_utc",
    "finished_at_utc",
    "duration_seconds",
    "energy_source",
    "cpu_energy_kwh",
    "gpu_energy_kwh",
    "ram_energy_kwh",
    "energy_kwh",
    "emissions_kgco2eq",
    "emissions_rate_kgco2eq_per_kwh",
    "algorithm_energy_kwh",
    "algorithm_emissions_kgco2eq",
]


@dataclass(frozen=True)
class CarbonResult:
    tracking_status: str
    started_at_utc: str
    finished_at_utc: str
    duration_seconds: float
    energy_source: str | None = None
    cpu_energy_kwh: float | None = None
    gpu_energy_kwh: float | None = None
    ram_energy_kwh: float | None = None
    energy_kwh: float | None = None
    emissions_kgco2eq: float | None = None
    emissions_rate_kgco2eq_per_kwh: float | None = None
    algorithm_energy_kwh: float | None = None
    algorithm_emissions_kgco2eq: float | None = None


@dataclass
class CarbonTrackingHandle:
    meter: EnergyMeter | None
    algorithm_energy: AlgorithmEnergy
    enabled: bool
    started_at: datetime


def emissions_kgco2eq(energy_joules: float, *, carbon_intensity_g_per_kwh: float) -> float:
    """CO2-equivalent emissions of ``energy_joules`` of electricity."""
    return energy_joules / JOULES_PER_KWH * carbon_intensity_g_per_kwh / GRAMS_PER_KG


def start_carbon_tracking(*, output_dir: Path, enabled: bool = True) -> CarbonTrackingHandle:
    meter: EnergyMeter | None = None
    if enabled:
        try:
            meter = create_energy_meter(output_dir)
        except Exception:
            logger.warning("Energy will not be recorded for this run.", exc_info=True)
    # Taken after the meter's slow setup, so the duration matches the energy.
    started_at = datetime.now(UTC)
    if meter is not None:
        try:
            meter.start()
        except Exception:
            logger.warning("Energy will not be recorded for this run.", exc_info=True)
            meter = None
    return CarbonTrackingHandle(
        meter=meter,
        algorithm_energy=AlgorithmEnergy(meter),
        enabled=enabled,
        started_at=started_at,
    )


def stop_carbon_tracking(
    handle: CarbonTrackingHandle, *, carbon_intensity_g_per_kwh: float | None = None
) -> dict[str, Any]:
    """Without a carbon intensity, energy is recorded and CO2 is left empty."""
    reading: EnergyReading | None = None
    if not handle.enabled:
        status = "disabled"
    elif handle.meter is None:
        status = "unavailable"
    else:
        try:
            reading = handle.meter.stop()
            status = "completed"
        except Exception:
            logger.warning("Reading the run's energy failed.", exc_info=True)
            status = "failed"
    finished_at = datetime.now(UTC)

    result = CarbonResult(
        tracking_status=status,
        started_at_utc=handle.started_at.isoformat(),
        finished_at_utc=finished_at.isoformat(),
        duration_seconds=(finished_at - handle.started_at).total_seconds(),
    )
    if reading is None:
        return asdict(result)
    result = replace(
        result,
        energy_source=reading.source,
        cpu_energy_kwh=reading.cpu_joules / JOULES_PER_KWH,
        gpu_energy_kwh=reading.gpu_joules / JOULES_PER_KWH,
        ram_energy_kwh=reading.ram_joules / JOULES_PER_KWH,
        energy_kwh=reading.total_joules / JOULES_PER_KWH,
    )
    algorithm_joules = handle.algorithm_energy.joules
    if algorithm_joules is not None:
        result = replace(result, algorithm_energy_kwh=algorithm_joules / JOULES_PER_KWH)
    if carbon_intensity_g_per_kwh is not None:
        result = replace(
            result,
            emissions_kgco2eq=emissions_kgco2eq(
                reading.total_joules, carbon_intensity_g_per_kwh=carbon_intensity_g_per_kwh
            ),
            emissions_rate_kgco2eq_per_kwh=carbon_intensity_g_per_kwh / GRAMS_PER_KG,
            algorithm_emissions_kgco2eq=(
                None
                if algorithm_joules is None
                else emissions_kgco2eq(
                    algorithm_joules, carbon_intensity_g_per_kwh=carbon_intensity_g_per_kwh
                )
            ),
        )
    return asdict(result)


def write_computer_metrics_csv(path: Path, run_id: str, result: dict[str, Any]) -> None:
    row = {"run_id": run_id, **result}
    write_csv(path, FIELDNAMES, [row])
