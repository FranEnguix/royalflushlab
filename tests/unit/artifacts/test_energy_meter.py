from __future__ import annotations

import socket
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from royalflushlab.artifacts import energy_meter
from royalflushlab.artifacts.energy_meter import (
    APPLE_SOURCE,
    AppleEnergyMeter,
    CodeCarbonEnergyMeter,
    codecarbon_source,
    create_energy_meter,
    is_apple_silicon,
)

needs_apple = pytest.mark.skipif(not is_apple_silicon(), reason="needs an Apple silicon Mac")


def _apple_meter(**counters: int | None) -> AppleEnergyMeter:
    meter = AppleEnergyMeter.__new__(AppleEnergyMeter)
    values = {"cpu_total_mj": 2000, "gpu_mj": 3000, "gpu_sram_mj": 500, "dram_mj": 1000, **counters}
    meter._monitor = SimpleNamespace(end_window=lambda _name: SimpleNamespace(**values))
    return meter


def test_apple_counters_are_converted_to_joules() -> None:
    reading = _apple_meter().stop()
    assert (reading.cpu_joules, reading.gpu_joules, reading.ram_joules) == (2.0, 3.5, 1.0)
    assert reading.total_joules == 6.5
    assert reading.source == APPLE_SOURCE


@pytest.mark.parametrize("missing", ["cpu_total_mj", "gpu_mj", "dram_mj"])
def test_a_missing_apple_counter_is_an_error_not_zero(missing: str) -> None:
    with pytest.raises(RuntimeError, match="does not report"):
        _apple_meter(**{missing: None}).stop()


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
        reading = meter.stop()
    assert reading.total_joules > 0
    assert reading.source.startswith("codecarbon:")


def test_codecarbon_source_names_each_method_in_a_stable_order() -> None:
    ram = type("RAM", (), {})()
    cpu = type("CPU", (), {"_mode": "intel_rapl"})()
    assert codecarbon_source([ram, cpu]) == "codecarbon:CPU=intel_rapl+RAM"
    assert codecarbon_source([cpu, ram]) == codecarbon_source([ram, cpu])
