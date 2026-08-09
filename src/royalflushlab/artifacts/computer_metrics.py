"""`common/computer_metrics.csv`: wall-clock duration, energy, and emissions.

Wraps ``codecarbon``; failures are caught narrowly and mapped to the
documented ``tracking_status`` values rather than propagated, per
design_decisions.md item 14. Exposed as plain start/stop functions (rather
than a context manager) so the caller can start tracking before, and stop
it inside the `finally` of, an existing try/finally block without having to
restructure that block's indentation.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from royalflushlab.artifacts.csv_io import write_csv

FIELDNAMES = [
    "run_id",
    "tracking_status",
    "started_at_utc",
    "finished_at_utc",
    "duration_seconds",
    "cpu_energy_kwh",
    "gpu_energy_kwh",
    "ram_energy_kwh",
    "energy_kwh",
    "emissions_kgco2eq",
    "emissions_rate_kgco2eq_per_kwh",
]


@dataclass
class CarbonResult:
    tracking_status: str
    started_at_utc: str
    finished_at_utc: str
    duration_seconds: float
    cpu_energy_kwh: float | None = None
    gpu_energy_kwh: float | None = None
    ram_energy_kwh: float | None = None
    energy_kwh: float | None = None
    emissions_kgco2eq: float | None = None
    emissions_rate_kgco2eq_per_kwh: float | None = None


@dataclass
class CarbonTrackingHandle:
    tracker: Any | None
    enabled: bool
    started_at: datetime


def start_carbon_tracking(*, output_dir: Path, enabled: bool = True) -> CarbonTrackingHandle:
    started_at = datetime.now(UTC)
    tracker = None
    if enabled:
        try:
            from codecarbon import EmissionsTracker

            tracker = EmissionsTracker(
                output_dir=str(output_dir), output_methods=[], log_level="error"
            )
            tracker.start()
        except Exception:
            tracker = None
    return CarbonTrackingHandle(tracker=tracker, enabled=enabled, started_at=started_at)


def stop_carbon_tracking(handle: CarbonTrackingHandle) -> dict[str, Any]:
    finished_at = datetime.now(UTC)
    duration = (finished_at - handle.started_at).total_seconds()

    if not handle.enabled:
        status = "disabled"
    elif handle.tracker is None:
        status = "unavailable"
    else:
        status = "completed"

    if status in ("disabled", "unavailable"):
        return CarbonResult(
            tracking_status=status,
            started_at_utc=handle.started_at.isoformat(),
            finished_at_utc=finished_at.isoformat(),
            duration_seconds=duration,
        ).__dict__

    try:
        tracker = handle.tracker
        assert tracker is not None
        emissions = tracker.stop()
        total_energy_kwh = float(tracker._total_energy.kWh)
        return CarbonResult(
            tracking_status="completed",
            started_at_utc=handle.started_at.isoformat(),
            finished_at_utc=finished_at.isoformat(),
            duration_seconds=duration,
            cpu_energy_kwh=float(tracker._total_cpu_energy.kWh),
            gpu_energy_kwh=float(tracker._total_gpu_energy.kWh),
            ram_energy_kwh=float(tracker._total_ram_energy.kWh),
            energy_kwh=total_energy_kwh,
            emissions_kgco2eq=float(emissions) if emissions is not None else None,
            emissions_rate_kgco2eq_per_kwh=(
                float(emissions) / total_energy_kwh if emissions and total_energy_kwh else None
            ),
        ).__dict__
    except Exception:
        return CarbonResult(
            tracking_status="failed",
            started_at_utc=handle.started_at.isoformat(),
            finished_at_utc=finished_at.isoformat(),
            duration_seconds=duration,
        ).__dict__


def write_computer_metrics_csv(path: Path, run_id: str, result: dict[str, Any]) -> None:
    row = {"run_id": run_id, **result}
    write_csv(path, FIELDNAMES, [row])
