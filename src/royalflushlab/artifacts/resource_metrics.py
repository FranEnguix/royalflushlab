"""`common/resource_metrics.csv`: process resource use sampled at activity boundaries."""

from __future__ import annotations

import logging
from functools import cache
from pathlib import Path
from typing import Any

import psutil
import torch

from royalflushlab.artifacts.csv_io import write_csv

logger = logging.getLogger(__name__)

FIELDNAMES = [
    "run_id",
    "record_type",
    "checkpoint_id",
    "activity_scope",
    "agent_id",
    "global_round",
    "local_round",
    "consensus_iteration",
    "sampled_at_utc",
    "algorithm_elapsed_seconds",
    "wall_time_seconds",
    "process_cpu_percent",
    "process_rss_bytes",
    "process_vms_bytes",
    "gpu_memory_allocated_bytes",
    "gpu_memory_reserved_bytes",
    "gpu_device_utilization_percent",
    "gpu_device_memory_used_bytes",
]


@cache
def warn_gpu_utilization_unavailable(reason: str) -> None:
    """Logs each distinct reason once, not once per sample."""
    logger.warning("GPU utilization is unavailable and will be left empty: %s", reason)


def gpu_utilization_percent(device: torch.device) -> int | None:
    """Device-wide utilization over the driver's last sample period (between
    1/6 second and 1 second), or ``None`` when the driver cannot report it
    (e.g. MIG partitions). A failed query never fails the run."""
    try:
        return int(torch.cuda.utilization(device))
    except Exception as exc:  # NVML raises its own error types, unknown without the library
        warn_gpu_utilization_unavailable(f"{type(exc).__name__}: {exc}")
        return None


def sample_resources(process: psutil.Process, *, device: torch.device) -> dict[str, Any]:
    memory = process.memory_info()
    gpu_allocated = None
    gpu_reserved = None
    gpu_utilization = None
    if device.type == "cuda" and torch.cuda.is_available():
        gpu_allocated = torch.cuda.memory_allocated(device)
        gpu_reserved = torch.cuda.memory_reserved(device)
        gpu_utilization = gpu_utilization_percent(device)
    elif device.type == "mps":
        # PyTorch does not report utilization for Apple GPUs.
        gpu_allocated = torch.mps.current_allocated_memory()
        gpu_reserved = torch.mps.driver_allocated_memory()
    return {
        "process_cpu_percent": process.cpu_percent(interval=None),
        "process_rss_bytes": memory.rss,
        "process_vms_bytes": memory.vms,
        "gpu_memory_allocated_bytes": gpu_allocated,
        "gpu_memory_reserved_bytes": gpu_reserved,
        "gpu_device_utilization_percent": gpu_utilization,
        "gpu_device_memory_used_bytes": None,
    }


def write_resource_metrics_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    write_csv(path, FIELDNAMES, rows)
