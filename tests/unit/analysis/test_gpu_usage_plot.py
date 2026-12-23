from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import plotly.graph_objects as go
import pytest

from royalflushlab.analysis.resource_plots import (
    plot_gpu_usage_up_to_budget,
    plot_resource_usage_up_to_budget,
)
from royalflushlab.analysis.scan import RunRecord
from tests.unit.analysis.test_plot_readability import _record

HEADER = (
    "record_type,algorithm_elapsed_seconds,process_cpu_percent,process_rss_bytes,"
    "gpu_memory_allocated_bytes,gpu_memory_reserved_bytes,gpu_device_utilization_percent\n"
)


def _write(run_dir: Path, rows: list[str]) -> None:
    (run_dir / "common").mkdir(parents=True)
    (run_dir / "common" / "resource_metrics.csv").write_text(
        HEADER + "run_start,0,0,0,,,\n" + "".join(f"sample,{row}\n" for row in rows),
        encoding="utf-8",
    )


def test_gpu_usage_reports_utilization_and_memory_up_to_the_budget(
    tmp_path: Path,
    figures: list[go.Figure],
) -> None:
    run_dir = tmp_path / "run_seed1"
    _write(
        run_dir,
        [
            "1.0,1,1,100000000,300000000,40",
            "2.0,1,1,200000000,400000000,60",
            "3.0,1,1,900000000,900000000,100",  # after the budget was reached
        ],
    )

    plot_gpu_usage_up_to_budget(
        {"local": _record(run_dir)},
        elapsed_cutoff_by_run={run_dir: 2.5},
        output_path=tmp_path / "p.png",
    )

    traces = {t.name: t for t in figures[0].data}
    assert list(traces["Mean GPU utilization (%)"].y) == pytest.approx([50.0])
    assert list(traces["Mean peak GPU memory allocated (MB)"].y) == [200.0]
    assert list(traces["Mean peak GPU memory reserved (MB)"].y) == [400.0]
    assert (
        traces["Mean GPU utilization (%)"].yaxis
        != traces["Mean peak GPU memory allocated (MB)"].yaxis
    )


def test_gpu_usage_omits_utilization_that_was_never_recorded(
    tmp_path: Path,
    figures: list[go.Figure],
) -> None:
    run_dir = tmp_path / "run_seed1"
    _write(run_dir, ["1.0,1,1,100000000,300000000,"])

    plot_gpu_usage_up_to_budget(
        {"local": _record(run_dir)},
        elapsed_cutoff_by_run={run_dir: 1.0},
        output_path=tmp_path / "p.png",
    )

    names = {t.name for t in figures[0].data}
    assert names == {"Mean peak GPU memory allocated (MB)", "Mean peak GPU memory reserved (MB)"}
    assert [a.text for a in figures[0].layout.annotations] == ["Peak memory (MB), mean ± SD"]


def test_gpu_usage_writes_nothing_for_a_cpu_study(tmp_path: Path) -> None:
    run_dir = tmp_path / "run_seed1"
    _write(run_dir, ["1.0,1,1,,,"])
    output_path = tmp_path / "p.png"

    plot_gpu_usage_up_to_budget(
        {"local": _record(run_dir)},
        elapsed_cutoff_by_run={run_dir: 1.0},
        output_path=output_path,
    )

    assert not output_path.exists()


@pytest.mark.parametrize("plot", [plot_gpu_usage_up_to_budget, plot_resource_usage_up_to_budget])
def test_memory_bars_are_the_mean_peak_across_seeds_with_sd(
    plot, tmp_path: Path, figures: list[go.Figure]
) -> None:
    # Each run's own peak comes first (100 and 300 MB); a lower later sample
    # must not pull it down.
    one, two = tmp_path / "run_seed1", tmp_path / "run_seed2"
    _write(one, ["1.0,1,100000000,100000000,100000000,40", "2.0,1,1,1,1,40"])
    _write(two, ["1.0,1,300000000,300000000,300000000,60"])
    record = replace(
        _record(one), runs=(RunRecord(seed=1, run_dir=one), RunRecord(seed=2, run_dir=two))
    )

    plot(
        {"col": record}, elapsed_cutoff_by_run={one: 2.0, two: 1.0}, output_path=tmp_path / "p.png"
    )

    memory = [t for t in figures[0].data if t.name.endswith("(MB)")]
    assert len(memory) == 2
    for trace in memory:
        assert list(trace.y) == pytest.approx([200.0])
        assert trace.error_y.array[0] == pytest.approx(20_000**0.5)
