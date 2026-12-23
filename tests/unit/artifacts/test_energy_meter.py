from __future__ import annotations

import socket
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from royalflushlab.artifacts import energy_meter
from royalflushlab.artifacts.energy_meter import (
    APPLE_SOURCE,
    AlgorithmEnergy,
    AppleEnergyMeter,
    CodeCarbonEnergyMeter,
    EnergyReading,
    codecarbon_source,
    create_energy_meter,
    is_apple_silicon,
)

needs_apple = pytest.mark.skipif(not is_apple_silicon(), reason="needs an Apple silicon Mac")


COUNTERS = {"cpu_total_mj": 2000, "gpu_mj": 3000, "gpu_sram_mj": 500, "dram_mj": 1000}


class FakeMonitor:
    """Counters that grow by the same amount with every reading."""

    def __init__(self, **changes: int | None) -> None:
        self.step = {**COUNTERS, **changes}
        self.reads = 0

    def get_cumulative_energy(self) -> SimpleNamespace:
        self.reads += 1
        return SimpleNamespace(
            **{k: None if v is None else v * self.reads for k, v in self.step.items()}
        )


def _apple_meter(monitor: FakeMonitor) -> AppleEnergyMeter:
    module = SimpleNamespace(AppleEnergyMonitor=lambda: monitor)
    with patch.dict(sys.modules, {"zeus_apple_silicon": module}):
        return AppleEnergyMeter()


def test_apple_counters_are_converted_to_joules_since_the_start() -> None:
    meter = _apple_meter(FakeMonitor())
    meter.start()
    reading = meter.read()
    assert (reading.cpu_joules, reading.gpu_joules, reading.ram_joules) == (2.0, 3.5, 1.0)
    assert reading.total_joules == 6.5
    assert reading.source == APPLE_SOURCE
    assert meter.stop().total_joules == 13.0


def test_the_cost_of_a_reading_is_measured() -> None:
    assert _apple_meter(FakeMonitor()).read_cost_joules == pytest.approx(6.5)


@pytest.mark.parametrize("missing", ["cpu_total_mj", "gpu_mj", "dram_mj"])
def test_a_missing_apple_counter_is_an_error_not_zero(missing: str) -> None:
    with pytest.raises(RuntimeError, match="does not report"):
        _apple_meter(FakeMonitor(**{missing: None}))


class ScriptedMeter:
    read_cost_joules = 1.0

    def __init__(self, *readings: float | Exception) -> None:
        self.readings = iter(readings)

    def start(self) -> None: ...

    def read(self) -> EnergyReading:
        value = next(self.readings)
        if isinstance(value, Exception):
            raise value
        return EnergyReading(cpu_joules=value, gpu_joules=0, ram_joules=0, source="s")

    def stop(self) -> EnergyReading:
        return self.read()


def test_algorithm_energy_skips_pauses_and_the_cost_of_reading() -> None:
    energy = AlgorithmEnergy(ScriptedMeter(0, 11, 100, 121))
    assert energy.joules == 0
    energy.resume()
    energy.pause()
    assert energy.joules == 10
    energy.resume()
    assert energy.joules == 10
    energy.pause()
    assert energy.joules == 30


def test_a_failed_reading_removes_algorithm_energy_instead_of_failing(
    caplog: pytest.LogCaptureFixture,
) -> None:
    energy = AlgorithmEnergy(ScriptedMeter(0, 11, RuntimeError("lost")))
    energy.resume()
    energy.pause()
    energy.resume()
    energy.pause()
    assert energy.joules is None
    assert "lost" in caplog.text


def test_algorithm_energy_is_none_without_a_meter() -> None:
    energy = AlgorithmEnergy(None)
    energy.resume()
    energy.pause()
    assert energy.joules is None


@needs_apple
def test_apple_counters_work_without_administrator_rights(tmp_path: Path) -> None:
    meter = create_energy_meter(tmp_path)
    meter.start()
    time.sleep(0.5)
    reading = meter.stop()
    assert reading.source == APPLE_SOURCE
    assert reading.total_joules > 0


def test_unusable_apple_counters_fall_back_to_codecarbon(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    with (
        patch.object(energy_meter, "is_apple_silicon", return_value=True),
        patch.object(energy_meter, "AppleEnergyMeter", side_effect=RuntimeError("no counters")),
    ):
        meter = create_energy_meter(tmp_path)
    assert isinstance(meter, CodeCarbonEnergyMeter)
    assert "using CodeCarbon" in caplog.text


def test_codecarbon_reads_energy_without_using_the_network(tmp_path: Path) -> None:
    with patch.object(socket.socket, "connect", side_effect=AssertionError("network used")):
        meter = CodeCarbonEnergyMeter(tmp_path)
        meter.start()
        time.sleep(0.5)
        middle = meter.read()
        reading = meter.stop()
    assert 0 < middle.total_joules <= reading.total_joules
    assert reading.source.startswith("codecarbon:")


def test_codecarbon_source_names_each_method_in_a_stable_order() -> None:
    ram = type("RAM", (), {})()
    cpu = type("CPU", (), {"_mode": "intel_rapl"})()
    assert codecarbon_source([ram, cpu]) == "codecarbon:CPU=intel_rapl+RAM"
    assert codecarbon_source([cpu, ram]) == codecarbon_source([ram, cpu])
