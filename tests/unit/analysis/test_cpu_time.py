from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import plotly.graph_objects as go
import pytest

from royalflushlab.analysis.aggregate import resource_usage_up_to
from royalflushlab.analysis.resource_plots import plot_resource_usage_up_to_budget
from royalflushlab.analysis.scan import RunRecord
from tests.unit.analysis.test_plot_readability import _record

HEADER = (
    "record_type,algorithm_elapsed_seconds,wall_time_seconds,process_cpu_percent,process_rss_bytes,"
    "gpu_memory_allocated_bytes,gpu_memory_reserved_bytes,gpu_device_utilization_percent\n"
)


def _write(run_dir: Path, rows: list[tuple[float, float, float]]) -> Path:
    (run_dir / "common").mkdir(parents=True)
    lines = [f"sample,{elapsed},{wall},{percent},1000,,,\n" for elapsed, wall, percent in rows]
    (run_dir / "common" / "resource_metrics.csv").write_text(
        HEADER + "".join(lines), encoding="utf-8"
    )
    return run_dir


def test_cpu_time_counts_algorithm_work_only(tmp_path: Path) -> None:
    run_dir = _write(
        tmp_path / "run_seed1",
        [
            (1.0, 1.0, 50.0),  # warmup: 0.5 CPU seconds
            (3.0, 3.0, 200.0),  # two busy cores for 2 s: 4 CPU seconds
            (3.0, 9.0, 100.0),  # evaluation: the algorithm clock is paused
            (4.0, 10.0, 100.0),  # after the budget was reached
        ],
    )

    usage = resource_usage_up_to(run_dir, cutoff_algorithm_elapsed_seconds=3.0)

    assert usage.cpu_time_seconds == pytest.approx(4.5)


def test_cpu_bar_is_the_mean_across_seeds_with_sd(tmp_path: Path, figures: list[go.Figure]) -> None:
    one = _write(tmp_path / "run_seed1", [(2.0, 2.0, 100.0)])
    two = _write(tmp_path / "run_seed2", [(4.0, 4.0, 100.0)])
    single = _write(tmp_path / "other" / "run_seed1", [(5.0, 5.0, 100.0)])
    both_seeds = replace(
        _record(one), runs=(RunRecord(seed=1, run_dir=one), RunRecord(seed=2, run_dir=two))
    )

    plot_resource_usage_up_to_budget(
        {"col": both_seeds, "local": _record(single)},
        elapsed_cutoff_by_run={one: 2.0, two: 4.0, single: 5.0},
        output_path=tmp_path / "p.png",
    )

    cpu = next(t for t in figures[0].data if t.name == "Mean CPU time (s)")
    assert list(cpu.x) == ["CoL", "Local"]
    assert list(cpu.y) == pytest.approx([3.0, 5.0])
    assert cpu.error_y.array[0] == pytest.approx(2**0.5)
    # One seed has no SD. Plotly draws None as a zero-width bar, but not NaN.
    assert math.isnan(cpu.error_y.array[1])
