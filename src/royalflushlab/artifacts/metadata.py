"""`metadata.csv`: environment and package metadata (long key-value format)."""

from __future__ import annotations

import platform
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any

import psutil
import torch

from royalflushlab.artifacts.csv_io import json_field, write_csv
from royalflushlab.training.device import resolve_device

FIELDNAMES = ["scope", "key", "value_json"]


def _package_version(name: str) -> str:
    try:
        return importlib_metadata.version(name)
    except importlib_metadata.PackageNotFoundError:
        return "unknown"


def _gpu_name() -> str | None:
    if torch.cuda.is_available():
        return torch.cuda.get_device_name(0)
    if torch.backends.mps.is_available():
        return torch.backends.mps.get_name()
    return None


def collect_metadata_rows(
    *, device_policy: str, resource_sampling_policy: str
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    def add(scope: str, key: str, value: Any) -> None:
        rows.append({"scope": scope, "key": key, "value_json": json_field(value)})

    add("platform", "royalflushlab_version", _package_version("royalflushlab"))

    add("runtime", "python_version", platform.python_version())
    add("runtime", "torch_version", torch.__version__)
    add("runtime", "torchvision_version", _package_version("torchvision"))
    add("runtime", "numpy_version", _package_version("numpy"))
    add("runtime", "pandas_version", _package_version("pandas"))
    add("runtime", "scikit_learn_version", _package_version("scikit-learn"))
    add("runtime", "codecarbon_version", _package_version("codecarbon"))
    add("runtime", "zeus_apple_silicon_version", _package_version("zeus-apple-silicon"))
    add("runtime", "psutil_version", _package_version("psutil"))

    add("hardware", "cpu_count", psutil.cpu_count(logical=True))
    add("hardware", "available_ram_bytes", psutil.virtual_memory().total)
    add("hardware", "gpu_name", _gpu_name())
    add("hardware", "cuda_available", torch.cuda.is_available())
    add("hardware", "cuda_version", torch.version.cuda)
    add("hardware", "mps_available", torch.backends.mps.is_available())

    add("system", "os_name", platform.system())
    add("system", "os_version", platform.version())
    add("system", "architecture", platform.machine())

    add("carbon_tracking", "device_policy", device_policy)
    add("runtime", "device", resolve_device(device_policy).type)
    add("resource_monitoring", "resource_sampling_policy", resource_sampling_policy)

    return rows


def write_metadata_csv(path: Path, *, device_policy: str, resource_sampling_policy: str) -> None:
    rows = collect_metadata_rows(
        device_policy=device_policy, resource_sampling_policy=resource_sampling_policy
    )
    write_csv(path, FIELDNAMES, rows)
