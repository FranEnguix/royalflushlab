"""`common/resource_metrics.csv`: process resource use sampled at activity boundaries."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import psutil
import torch

from royalflushlab.artifacts.csv_io import write_csv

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


def sample_resources(process: psutil.Process, *, device: torch.device) -> dict[str, Any]:
    memory = process.memory_info()
    gpu_allocated = None
    gpu_reserved = None
    if device.type == "cuda" and torch.cuda.is_available():
        gpu_allocated = torch.cuda.memory_allocated(device)
        gpu_reserved = torch.cuda.memory_reserved(device)
    return {
        "process_cpu_percent": process.cpu_percent(interval=None),
        "process_rss_bytes": memory.rss,
        "process_vms_bytes": memory.vms,
        "gpu_memory_allocated_bytes": gpu_allocated,
        "gpu_memory_reserved_bytes": gpu_reserved,
        "gpu_device_utilization_percent": None,
        "gpu_device_memory_used_bytes": None,
    }


def write_resource_metrics_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    write_csv(path, FIELDNAMES, rows)
