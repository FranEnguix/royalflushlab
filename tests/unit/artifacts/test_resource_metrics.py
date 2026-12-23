from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from unittest.mock import patch

import psutil
import pytest
import torch

from royalflushlab.artifacts import resource_metrics
from royalflushlab.artifacts.resource_metrics import sample_resources
from royalflushlab.budgets.clock import PausableClock
from tests.unit.analysis._helpers import build_experiment, populate_output_tree


@pytest.fixture
def fake_cuda():
    resource_metrics.warn_gpu_utilization_unavailable.cache_clear()
    with (
        patch("torch.cuda.is_available", return_value=True),
        patch("torch.cuda.memory_allocated", return_value=100),
        patch("torch.cuda.memory_reserved", return_value=200),
    ):
        yield


def test_cuda_sample_records_device_utilization(fake_cuda: None) -> None:
    with patch("torch.cuda.utilization", return_value=73):
        sample = sample_resources(psutil.Process(), device=torch.device("cuda"))
    assert sample["gpu_device_utilization_percent"] == 73
    assert sample["gpu_memory_allocated_bytes"] == 100


def test_cuda_sample_survives_unavailable_utilization_and_warns_once(
    fake_cuda: None, caplog: pytest.LogCaptureFixture
) -> None:
    with patch("torch.cuda.utilization", side_effect=RuntimeError("no driver")):
        samples = [
            sample_resources(psutil.Process(), device=torch.device("cuda")) for _ in range(2)
        ]
    assert [s["gpu_device_utilization_percent"] for s in samples] == [None, None]
    assert [s["gpu_memory_reserved_bytes"] for s in samples] == [200, 200]
    assert caplog.text.count("GPU utilization is unavailable") == 1


def test_cpu_sample_never_queries_the_gpu() -> None:
    with patch("torch.cuda.utilization") as utilization:
        sample = sample_resources(psutil.Process(), device=torch.device("cpu"))
    utilization.assert_not_called()
    assert sample["gpu_device_utilization_percent"] is None


def test_sampling_does_not_consume_the_algorithm_time_budget(tmp_path: Path) -> None:
    clocks: list[PausableClock] = []
    running_during_sample: list[bool] = []

    class RecordingClock(PausableClock):
        def __init__(self, time_fn: Callable[[], float]) -> None:
            super().__init__(time_fn)
            clocks.append(self)

    def spy(process: psutil.Process, *, device: torch.device) -> dict[str, object]:
        # The run_start sample comes before the clock exists.
        running_during_sample.append(bool(clocks) and clocks[-1]._segment_start is not None)
        return sample_resources(process, device=device)

    executor = "royalflushlab.artifacts.run_executor"
    with (
        patch(f"{executor}.PausableClock", RecordingClock),
        patch(f"{executor}.resource_metrics_artifacts.sample_resources", spy),
    ):
        populate_output_tree(
            tmp_path / "output",
            tmp_path / "graphs",
            build_experiment("exp-local", algorithm="local"),
            seeds=[1],
        )
    assert running_during_sample
    assert not any(running_during_sample)
