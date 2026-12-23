"""What is, and is not, measured at the start of a run."""

from __future__ import annotations

import csv
import time
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from royalflushlab.artifacts import run_executor
from royalflushlab.artifacts.run_executor import execute_run
from tests.unit.analysis._helpers import build_experiment, fake_bundle


def _execute(tmp_path: Path, **kwargs: Any) -> Path:
    run_dir = tmp_path / "run_seed1"
    with patch("royalflushlab.artifacts.run_executor.load_dataset_bundle", fake_bundle):
        execute_run(
            build_experiment("exp", algorithm="local"),
            seed=1,
            run_dir=run_dir,
            graphs_dir=tmp_path / "graphs",
            enable_carbon_tracking=False,
            **kwargs,
        )
    return run_dir


def _rows(run_dir: Path, name: str) -> list[dict[str, str]]:
    with (run_dir / "common" / name).open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def test_tracker_startup_is_not_algorithm_time(tmp_path: Path) -> None:
    real_start = run_executor.computer_metrics_artifacts.start_carbon_tracking

    def slow_start(**kwargs: Any) -> Any:
        time.sleep(0.5)
        return real_start(**kwargs)

    with patch.object(run_executor.computer_metrics_artifacts, "start_carbon_tracking", slow_start):
        run_dir = _execute(tmp_path)

    first_evaluation = next(
        r for r in _rows(run_dir, "timings.csv") if r["record_type"] == "evaluation"
    )
    assert float(first_evaluation["algorithm_elapsed_seconds"]) < 0.1


def test_memory_baseline_is_sampled_after_warmup_and_before_the_models(tmp_path: Path) -> None:
    events: list[str] = []

    def record(name: str, real: Any) -> Any:
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            events.append(name)
            return real(*args, **kwargs)

        return wrapper

    resources = run_executor.resource_metrics_artifacts
    with (
        patch.object(run_executor, "warm_up", record("warmup", run_executor.warm_up)),
        patch.object(resources, "sample_resources", record("sample", resources.sample_resources)),
        patch.object(
            run_executor, "_build_algorithm", record("build", run_executor._build_algorithm)
        ),
    ):
        run_dir = _execute(tmp_path)

    assert events[:3] == ["warmup", "sample", "build"]
    first = _rows(run_dir, "resource_metrics.csv")[0]
    assert first["record_type"] == "run_start"
    assert float(first["algorithm_elapsed_seconds"]) == 0.0


def test_warmup_does_not_change_results_or_work_counts(tmp_path: Path) -> None:
    with_warmup = _execute(tmp_path / "a")
    with patch.object(run_executor, "warm_up"):
        without_warmup = _execute(tmp_path / "b")

    def comparable(run_dir: Path) -> list[dict[str, str]]:
        measured = ("evaluated_at_utc",)
        return [
            {key: value for key, value in row.items() if key not in measured}
            for row in _rows(run_dir, "global_metrics.csv")
            if row["global_round"] == "1"
        ]

    assert comparable(with_warmup)
    assert comparable(with_warmup) == comparable(without_warmup)
    steps = [
        next(r for r in _rows(d, "timings.csv") if r["record_type"] == "global_round")[
            "cumulative_optimizer_steps"
        ]
        for d in (with_warmup, without_warmup)
    ]
    assert steps[0] == steps[1]
    training = float(_rows(with_warmup, "run_summary.csv")[0]["training_time_seconds"])
    algorithm = float(_rows(with_warmup, "run_summary.csv")[0]["algorithm_time_seconds"])
    assert training <= algorithm


@pytest.mark.parametrize("has_baseline", [True, False])
def test_peak_memory_is_reported_above_the_starting_level(
    tmp_path: Path, has_baseline: bool
) -> None:
    from royalflushlab.analysis.aggregate import resource_usage_up_to

    header = (
        "record_type,algorithm_elapsed_seconds,process_cpu_percent,process_rss_bytes,"
        "gpu_memory_allocated_bytes,gpu_memory_reserved_bytes,gpu_device_utilization_percent\n"
    )
    first = "run_start" if has_baseline else "evaluation"
    (tmp_path / "common").mkdir()
    (tmp_path / "common" / "resource_metrics.csv").write_text(
        header + f"{first},0,0,500,,,\nglobal_round,1,100,530,,,\nglobal_round,2,100,900,,,\n",
        encoding="utf-8",
    )

    usage = resource_usage_up_to(tmp_path, cutoff_algorithm_elapsed_seconds=1.0)

    # Results recorded before the baseline existed cannot be compared fairly.
    assert usage.peak_rss_above_start_bytes == (30.0 if has_baseline else None)
