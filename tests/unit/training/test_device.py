from __future__ import annotations

from unittest.mock import patch

import pytest
import torch

from royalflushlab.training.device import resolve_device, synchronize, synchronized_time

AVAILABLE = "torch.backends.mps.is_available"


def test_mps_policy_selects_the_apple_gpu() -> None:
    with patch(AVAILABLE, return_value=True):
        assert resolve_device("mps") == torch.device("mps")


def test_mps_policy_fails_clearly_without_an_apple_gpu() -> None:
    with patch(AVAILABLE, return_value=False), pytest.raises(RuntimeError, match="device: mps"):
        resolve_device("mps")


def test_auto_never_selects_the_apple_gpu() -> None:
    with patch(AVAILABLE, return_value=True), patch("torch.cuda.is_available", return_value=False):
        assert resolve_device("auto") == torch.device("cpu")


def test_auto_prefers_cuda() -> None:
    with patch("torch.cuda.is_available", return_value=True):
        assert resolve_device("auto") == torch.device("cuda")


@pytest.mark.parametrize(
    ("device", "expected"), [("cpu", []), ("mps", ["mps"]), ("cuda", ["cuda"])]
)
def test_synchronize_waits_only_for_the_device_in_use(device: str, expected: list[str]) -> None:
    called: list[str] = []
    with (
        patch("torch.mps.synchronize", lambda: called.append("mps")),
        patch("torch.cuda.synchronize", lambda _device: called.append("cuda")),
    ):
        synchronize(torch.device(device))
    assert called == expected


def test_synchronized_time_waits_before_reading_the_clock() -> None:
    order: list[str] = []

    def read_clock() -> float:
        order.append("read")
        return 1.0

    with patch("torch.mps.synchronize", lambda: order.append("wait")):
        assert synchronized_time(torch.device("mps"), read_clock) == 1.0
    assert order == ["wait", "read"]
