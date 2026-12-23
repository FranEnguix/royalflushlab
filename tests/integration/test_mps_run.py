"""Runs the real pipeline on an Apple GPU; skipped on machines without one."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest
import torch

from royalflushlab.artifacts.run_executor import execute_run
from royalflushlab.config.schemas.experiment import ConcreteExperiment
from tests.integration.test_fashion_mnist_cnn import _experiment, _fake_fashion_mnist_bundle

pytestmark = pytest.mark.skipif(
    not torch.backends.mps.is_available(), reason="needs an Apple GPU (MPS)"
)

KAPPA_PARAMS = {
    "consensus_iterations": 2,
    "consensus_step_warmup_iterations": 2,
    "bootstrap_epochs": 1,
    "similarity_function": "cosine",
    "intra_coalition_probability": 0.8,
    "kappa": 0.5,
}
TOPOLOGY = {"source": "generated", "seed_policy": "fixed", "name": "complete", "seed": 1}


def _run(tmp_path: Path, *, device: str, algorithm: object) -> Path:
    raw = _experiment().to_dict()
    raw["runtime"] = {**raw["runtime"], "device": device}
    raw["algorithm"] = algorithm
    if isinstance(algorithm, dict) and algorithm["name"] == "sim_sacoal_kappa":
        raw["topology"] = TOPOLOGY
    # Only a work budget: a time budget would stop the devices at different rounds.
    raw["budgets"] = {**raw["budgets"], "training_examples": 200, "algorithm_time_seconds": 0.001}
    run_dir = tmp_path / device / "run_seed1"
    with patch(
        "royalflushlab.artifacts.run_executor.load_dataset_bundle", _fake_fashion_mnist_bundle
    ):
        execute_run(
            ConcreteExperiment.from_dict(raw),
            seed=1,
            run_dir=run_dir,
            graphs_dir=tmp_path / "graphs",
            enable_carbon_tracking=False,
        )
    return run_dir


@pytest.mark.parametrize(
    "algorithm",
    [
        "local",
        {"name": "fedprox", "params": {"mu": 0.1}},
        {"name": "sim_sacoal_kappa", "params": KAPPA_PARAMS},
    ],
    ids=["local", "fedprox", "sim_sacoal_kappa"],
)
def test_run_completes_and_records_gpu_memory(tmp_path: Path, algorithm: object) -> None:
    run_dir = _run(tmp_path, device="mps", algorithm=algorithm)
    resources = pd.read_csv(run_dir / "common" / "resource_metrics.csv")
    assert (resources["gpu_memory_allocated_bytes"].iloc[1:] > 0).all()
    assert (resources["gpu_memory_reserved_bytes"] >= resources["gpu_memory_allocated_bytes"]).all()
    assert resources["gpu_device_utilization_percent"].isna().all()
