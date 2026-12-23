"""Compute device selection and correct timing of work that runs on it."""

from __future__ import annotations

from collections.abc import Callable

import torch


def resolve_device(policy: str) -> torch.device:
    """Device for a ``runtime.device`` policy.

    ``auto`` prefers CUDA, then an Apple GPU, then the CPU.
    """
    if policy == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("device: mps needs an Apple GPU, which PyTorch cannot find here.")
        return torch.device("mps")
    if policy == "cuda":
        return torch.device("cuda")
    if policy == "cpu":
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def synchronize(device: torch.device) -> None:
    """Wait for all work queued on ``device``; does nothing on a CPU."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def synchronized_time(device: torch.device, time_fn: Callable[[], float]) -> float:
    """Read ``time_fn`` once ``device`` is idle.

    A GPU runs work in the background, so a clock read without waiting
    charges the unfinished part to whatever is measured next.
    """
    synchronize(device)
    return time_fn()
