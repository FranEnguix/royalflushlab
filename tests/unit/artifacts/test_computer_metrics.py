from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from royalflushlab.artifacts import computer_metrics
from royalflushlab.artifacts.computer_metrics import (
    start_carbon_tracking,
    stop_carbon_tracking,
    write_computer_metrics_csv,
)
from royalflushlab.artifacts.energy_meter import EnergyReading


def test_disabled_tracking_reports_disabled_status(tmp_path: Path) -> None:
    handle = start_carbon_tracking(output_dir=tmp_path, enabled=False)
    result = stop_carbon_tracking(handle)
    assert result["tracking_status"] == "disabled"
    assert result["energy_kwh"] is None


def test_disabled_tracking_still_measures_duration(tmp_path: Path) -> None:
    handle = start_carbon_tracking(output_dir=tmp_path, enabled=False)
    result = stop_carbon_tracking(handle)
    assert result["duration_seconds"] >= 0.0
    assert result["started_at_utc"]
    assert result["finished_at_utc"]


def test_write_computer_metrics_csv_includes_run_id(tmp_path: Path) -> None:
    handle = start_carbon_tracking(output_dir=tmp_path, enabled=False)
    result = stop_carbon_tracking(handle)
    path = tmp_path / "computer_metrics.csv"
    write_computer_metrics_csv(path, "run_seed1", result)
    content = path.read_text(encoding="utf-8")
    assert "run_seed1" in content
    assert "disabled" in content


class FakeMeter:
    read_cost_joules = 0.0

    def __init__(self, *, fail_on: str | None = None) -> None:
        self.fail_on = fail_on

    def start(self) -> None:
        if self.fail_on == "start":
            raise RuntimeError("no start")

    def read(self) -> EnergyReading:
        return EnergyReading(cpu_joules=0, gpu_joules=0, ram_joules=0, source="fake")

    def stop(self) -> EnergyReading:
        if self.fail_on == "stop":
            raise RuntimeError("no stop")
        return EnergyReading(
            cpu_joules=1_800_000, gpu_joules=1_200_000, ram_joules=600_000, source="fake"
        )


def _track(tmp_path: Path, meter: FakeMeter, intensity: float | None) -> dict[str, Any]:
    with patch.object(computer_metrics, "create_energy_meter", return_value=meter):
        handle = start_carbon_tracking(output_dir=tmp_path)
    return stop_carbon_tracking(handle, carbon_intensity_g_per_kwh=intensity)


def test_co2_is_energy_times_carbon_intensity(tmp_path: Path) -> None:
    result = _track(tmp_path, FakeMeter(), 153.6)
    assert result["tracking_status"] == "completed"
    assert result["energy_source"] == "fake"
    assert result["energy_kwh"] == pytest.approx(1.0)
    assert result["emissions_kgco2eq"] == pytest.approx(0.1536)
    assert result["emissions_rate_kgco2eq_per_kwh"] == pytest.approx(0.1536)


def test_energy_is_kept_and_co2_left_empty_without_an_intensity(tmp_path: Path) -> None:
    result = _track(tmp_path, FakeMeter(), None)
    assert result["energy_kwh"] == pytest.approx(1.0)
    assert result["emissions_kgco2eq"] is None
    assert result["emissions_rate_kgco2eq_per_kwh"] is None


@pytest.mark.parametrize(("fail_on", "status"), [("start", "unavailable"), ("stop", "failed")])
def test_meter_failures_are_logged_and_never_raised(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, fail_on: str, status: str
) -> None:
    result = _track(tmp_path, FakeMeter(fail_on=fail_on), 100)
    assert result["tracking_status"] == status
    assert result["energy_kwh"] is None
    assert f"no {fail_on}" in caplog.text
