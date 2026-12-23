"""Energy used by a run, read from hardware counters where possible.

An Apple silicon Mac reports CPU, GPU, and memory energy through counters that
need no administrator rights. Other machines use CodeCarbon, which reads
NVIDIA's own energy counter and measures or estimates the CPU, depending on the
machine. ``EnergyReading.source`` says which, because values from different
sources must not be compared.
"""

from __future__ import annotations

import logging
import platform
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

logger = logging.getLogger(__name__)

JOULES_PER_KWH = 3_600_000.0
MILLIJOULES_PER_JOULE = 1000.0
APPLE_SOURCE = "apple_counters"
CALIBRATION_READS = 50


@dataclass(frozen=True)
class EnergyReading:
    cpu_joules: float
    gpu_joules: float
    ram_joules: float
    source: str

    @property
    def total_joules(self) -> float:
        return self.cpu_joules + self.gpu_joules + self.ram_joules


class EnergyMeter(Protocol):
    read_cost_joules: float
    """Energy that one reading itself uses, on average."""

    def start(self) -> None: ...

    def read(self) -> EnergyReading:
        """Energy used since ``start``."""
        ...

    def stop(self) -> EnergyReading: ...


class AppleEnergyMeter:
    """Whole-chip energy: other programs that are running are included."""

    def __init__(self) -> None:
        from zeus_apple_silicon import AppleEnergyMonitor

        self._monitor = AppleEnergyMonitor()
        self.read_cost_joules = self._calibrate_read_cost()

    def _calibrate_read_cost(self) -> float:
        """A reading takes a few milliseconds of CPU work, which would add up
        over the many short segments of an asynchronous algorithm."""
        first = self._counters()
        for _ in range(CALIBRATION_READS):
            last = self._counters()
        return (last.total_joules - first.total_joules) / CALIBRATION_READS

    def _counters(self) -> EnergyReading:
        """Energy since the machine started."""
        used = self._monitor.get_cumulative_energy()
        # A chip without one of these counters must not pass as a zero reading.
        if used.cpu_total_mj is None or used.gpu_mj is None or used.dram_mj is None:
            raise RuntimeError("This Apple chip does not report CPU, GPU, and memory energy.")
        return EnergyReading(
            cpu_joules=used.cpu_total_mj / MILLIJOULES_PER_JOULE,
            gpu_joules=(used.gpu_mj + (used.gpu_sram_mj or 0)) / MILLIJOULES_PER_JOULE,
            ram_joules=used.dram_mj / MILLIJOULES_PER_JOULE,
            source=APPLE_SOURCE,
        )

    def start(self) -> None:
        self._opening = self._counters()

    def read(self) -> EnergyReading:
        now = self._counters()
        return EnergyReading(
            cpu_joules=now.cpu_joules - self._opening.cpu_joules,
            gpu_joules=now.gpu_joules - self._opening.gpu_joules,
            ram_joules=now.ram_joules - self._opening.ram_joules,
            source=now.source,
        )

    def stop(self) -> EnergyReading:
        return self.read()


class CodeCarbonEnergyMeter:
    """Only CodeCarbon's energy is used, never its CO2."""

    read_cost_joules = 0.0  # a reading takes under a millisecond

    def __init__(self, output_dir: Path) -> None:
        from codecarbon import OfflineEmissionsTracker

        # Offline, because the online tracker looks up the machine's location.
        # The country only affects the CO2 value, which is ignored.
        self._tracker = OfflineEmissionsTracker(
            country_iso_code="USA",
            output_dir=str(output_dir),
            output_methods=[],
            log_level="error",
        )

    def start(self) -> None:
        self._tracker.start()

    def read(self) -> EnergyReading:
        self._tracker._measure_power_and_energy()
        return self._totals()

    def stop(self) -> EnergyReading:
        self._tracker.stop()
        return self._totals()

    def _totals(self) -> EnergyReading:
        return EnergyReading(
            cpu_joules=float(self._tracker._total_cpu_energy.kWh) * JOULES_PER_KWH,
            gpu_joules=float(self._tracker._total_gpu_energy.kWh) * JOULES_PER_KWH,
            ram_joules=float(self._tracker._total_ram_energy.kWh) * JOULES_PER_KWH,
            source=codecarbon_source(self._tracker._hardware),
        )


class AlgorithmEnergy:
    """Adds up energy only while the algorithm works, not while it is measured.

    The energy counterpart of ``PausableClock``. A failed reading never fails
    the run: the total becomes ``None``, because part of it would be missing.
    """

    def __init__(self, meter: EnergyMeter | None) -> None:
        self._meter = meter
        self._total_joules = 0.0
        self._segment_start: float | None = None

    @property
    def joules(self) -> float | None:
        """Energy of the finished segments."""
        return None if self._meter is None else self._total_joules

    def resume(self) -> None:
        self._segment_start = self._read()

    def pause(self) -> None:
        now = self._read()
        if self._meter is not None and now is not None and self._segment_start is not None:
            # Not clamped at zero: a tiny segment can measure slightly below
            # the average reading cost, and clamping would bias the total.
            self._total_joules += now - self._segment_start - self._meter.read_cost_joules
        self._segment_start = None

    def _read(self) -> float | None:
        if self._meter is None:
            return None
        try:
            return self._meter.read().total_joules
        except Exception:
            logger.warning("Algorithm energy will not be recorded for this run.", exc_info=True)
            self._meter = None
            return None


def codecarbon_source(hardware: list[Any]) -> str:
    """Name each tracked part with its method, e.g. ``codecarbon:CPU=cpu_load+RAM``."""
    parts = []
    for part in hardware:
        mode = getattr(part, "_mode", None)
        parts.append(f"{type(part).__name__}={mode}" if mode else type(part).__name__)
    return "codecarbon:" + "+".join(sorted(parts))


def is_apple_silicon() -> bool:
    return platform.system() == "Darwin" and platform.machine() == "arm64"


def create_energy_meter(output_dir: Path) -> EnergyMeter:
    if is_apple_silicon():
        try:
            return AppleEnergyMeter()
        except Exception as exc:  # the native library raises its own error types
            logger.warning("Apple energy counters are unavailable, using CodeCarbon: %s", exc)
    return CodeCarbonEnergyMeter(output_dir)
