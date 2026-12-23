from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from royalflushlab.analysis.aggregate import RunSummary
from royalflushlab.analysis.energy_plots import (
    plot_energy_and_emissions,
    without_incomparable_energy,
)
from royalflushlab.analysis.run_energy import RunEnergy, read_run_energy
from royalflushlab.analysis.tables import runtime_sustainability_table
from tests.unit.analysis.test_plots import _summary

HEADER = "run_id,energy_source,energy_kwh,algorithm_energy_kwh,emissions_rate_kgco2eq_per_kwh\n"


def _run(joules: float | None, *, source: str = "s", intensity: float = 360.0) -> RunSummary:
    return replace(
        _summary(),
        energy_joules=joules,
        energy_source=None if joules is None else source,
        emissions_mg=None if joules is None else joules * intensity / 3600,
        carbon_intensity_g_per_kwh=None if joules is None else intensity,
    )


def _draw(runs: dict[str, list[RunSummary]], tmp_path: Path) -> list[Any]:
    captured: list[Any] = []
    with patch("plotly.graph_objects.Figure.write_image", lambda self, _p: captured.append(self)):
        plot_energy_and_emissions(runs, output_path=tmp_path / "plot.png")
    return captured


def _write(run_dir: Path, text: str) -> Path:
    (run_dir / "common").mkdir(parents=True)
    (run_dir / "common" / "computer_metrics.csv").write_text(text, encoding="utf-8")
    return run_dir


def test_reads_only_the_algorithm_energy_of_the_whole_run(tmp_path: Path) -> None:
    energy = read_run_energy(_write(tmp_path, HEADER + "r,apple_counters,0.9,0.5,0.0004\n"))
    assert energy.joules == pytest.approx(1_800_000)
    assert energy.emissions_mg == pytest.approx(200)
    assert energy.carbon_intensity_g_per_kwh == 0.4
    assert energy.source == "apple_counters"


def test_co2_at_a_checkpoint_uses_the_energy_at_that_checkpoint(tmp_path: Path) -> None:
    run_dir = _write(tmp_path, HEADER + "r,apple_counters,0.9,0.5,0.0004\n")
    energy = read_run_energy(run_dir, joules=900_000)
    assert energy.joules == 900_000
    assert energy.emissions_mg == pytest.approx(100)


def test_energy_is_kept_without_a_carbon_intensity(tmp_path: Path) -> None:
    energy = read_run_energy(_write(tmp_path, HEADER + "r,apple_counters,0.9,0.5,\n"))
    assert energy.joules == pytest.approx(1_800_000)
    assert energy.emissions_mg is None


def test_older_results_with_only_a_whole_run_total_have_no_energy(tmp_path: Path) -> None:
    text = "run_id,energy_source,energy_kwh,emissions_kgco2eq\nr,apple_counters,1.0,0.1\n"
    assert read_run_energy(_write(tmp_path, text)) == RunEnergy()


def test_plot_has_separate_panels_with_mean_and_sd_across_seeds(tmp_path: Path) -> None:
    (figure,) = _draw({"local": [_run(100), _run(200)], "fedavg": [_run(50)]}, tmp_path)
    energy, co2 = figure.data
    assert list(energy.y) == [50, 150]
    assert list(co2.y) == pytest.approx([5, 15])
    assert math.isnan(energy.error_y.array[0])
    assert energy.error_y.array[1] == pytest.approx(70.71, abs=0.01)
    assert energy.xaxis != co2.xaxis


def test_nothing_is_drawn_without_energy(tmp_path: Path) -> None:
    assert _draw({"local": [_run(None)]}, tmp_path) == []


def test_energy_from_different_sources_is_left_out() -> None:
    runs = {"local": [_run(100, source="a")], "fedavg": [_run(50, source="b")]}
    kept, messages = without_incomparable_energy(runs)
    assert "different sources" in messages[0]
    assert all(s.energy_joules is None and s.emissions_mg is None for r in kept.values() for s in r)
    assert runs["local"][0].energy_joules == 100


def test_different_intensities_leave_out_only_co2() -> None:
    kept, messages = without_incomparable_energy({"local": [_run(100), _run(100, intensity=40)]})
    assert "carbon intensities" in messages[0]
    assert [s.energy_joules for s in kept["local"]] == [100, 100]
    assert [s.emissions_mg for s in kept["local"]] == [None, None]


def test_comparable_energy_is_unchanged_even_if_one_run_has_none() -> None:
    runs = {"local": [_run(100), _run(None)]}
    assert without_incomparable_energy(runs) == (runs, [])


def test_table_shows_small_runs_as_nonzero_values() -> None:
    latex = runtime_sustainability_table(
        "cell",
        {"local": [_run(165, intensity=458)]},
        budget_name="b",
        group_name="g",
        analysis_seed=0,
    )
    assert "165.0000" in latex
    assert "20.9917" in latex
