from __future__ import annotations

from pathlib import Path

from royalflushlab.artifacts.computer_metrics import (
    start_carbon_tracking,
    stop_carbon_tracking,
    write_computer_metrics_csv,
)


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
