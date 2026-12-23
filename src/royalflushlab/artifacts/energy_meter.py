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
WINDOW_NAME = "run"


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
    def start(self) -> None: ...

    def stop(self) -> EnergyReading: ...


class AppleEnergyMeter:
    """Whole-chip energy: other programs that are running are included."""

    def __init__(self) -> None:
        from zeus_apple_silicon import AppleEnergyMonitor

        self._monitor = AppleEnergyMonitor()

    def start(self) -> None:
        self._monitor.begin_window(WINDOW_NAME)

    def stop(self) -> EnergyReading:
        used = self._monitor.end_window(WINDOW_NAME)
        # A chip without one of these counters must not pass as a zero reading.
        if used.cpu_total_mj is None or used.gpu_mj is None or used.dram_mj is None:
            raise RuntimeError("This Apple chip does not report CPU, GPU, and memory energy.")
        return EnergyReading(
            cpu_joules=used.cpu_total_mj / MILLIJOULES_PER_JOULE,
            gpu_joules=(used.gpu_mj + (used.gpu_sram_mj or 0)) / MILLIJOULES_PER_JOULE,
            ram_joules=used.dram_mj / MILLIJOULES_PER_JOULE,
            source=APPLE_SOURCE,
        )


class CodeCarbonEnergyMeter:
    """Only CodeCarbon's energy is used, never its CO2."""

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

    def stop(self) -> EnergyReading:
        self._tracker.stop()
        return EnergyReading(
            cpu_joules=float(self._tracker._total_cpu_energy.kWh) * JOULES_PER_KWH,
            gpu_joules=float(self._tracker._total_gpu_energy.kWh) * JOULES_PER_KWH,
            ram_joules=float(self._tracker._total_ram_energy.kWh) * JOULES_PER_KWH,
            source=codecarbon_source(self._tracker._hardware),
        )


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
