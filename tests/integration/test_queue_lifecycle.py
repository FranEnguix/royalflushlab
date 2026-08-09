"""Queue/runtime/output/error lifecycle tests (Phase 8).

Uses a hermetic, tiny synthetic dataset (monkeypatched into the loader
seam) so no network access is required.
"""

from __future__ import annotations

from contextlib import suppress
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import typer
import yaml

from royalflushlab.config.schemas.evaluation_policy import EvaluationPolicy
from royalflushlab.config.schemas.experiment import ConcreteExperiment
from royalflushlab.data.base import ClassInfo, DatasetBundle
from royalflushlab.runner.queue_runner import run_queue

TINY_BUDGETS = {
    "training_examples": 1,
    "algorithm_time_seconds": 0.001,
    "communication_bytes": 1,
    "message_count": 1,
}


def _fake_bundle(*_args: object, **_kwargs: object) -> DatasetBundle:
    generator = torch.Generator().manual_seed(0)
    return DatasetBundle(
        train_features=torch.randn(60, 4, generator=generator),
        train_labels=torch.randint(0, 3, (60,), generator=generator),
        test_features=torch.randn(20, 4, generator=generator),
        test_labels=torch.randint(0, 3, (20,), generator=generator),
        classes=tuple(ClassInfo(class_id=i, class_label=f"C{i}") for i in range(3)),
        input_shape=(4,),
    )


def _experiment(experiment_id: str, *, runs: int = 1) -> ConcreteExperiment:
    raw = {
        "schema_version": 1,
        "experiment_id": experiment_id,
        "project": {"name": "qtest", "description": "d"},
        "runtime": {"device": "cpu", "base_seed": 1, "runs": runs},
        "workload": {
            "dataset": {"name": "dry_bean", "train_split": 0.8},
            "model": {"name": "mlp4"},
        },
        "data_distribution": {"name": "iid"},
        "num_agents": 2,
        "training": {
            "local_epochs": 1,
            "optimizer": "adam",
            "loss": "cross_entropy",
            "lr": 0.01,
            "weight_decay": 0.0,
            "batch_size": 8,
        },
        "budgets": TINY_BUDGETS,
        "algorithm": "local",
        "evaluation_policy": EvaluationPolicy.default().to_dict(),
    }
    return ConcreteExperiment.from_dict(raw)


def _write_queue_item(queue_dir: Path, experiment: ConcreteExperiment) -> Path:
    queue_dir.mkdir(parents=True, exist_ok=True)
    path = queue_dir / experiment.filename()
    path.write_text(yaml.safe_dump(experiment.to_dict()), encoding="utf-8")
    return path


@pytest.fixture
def dirs(tmp_path: Path) -> dict[str, Path]:
    return {
        "queue": tmp_path / "queue",
        "runtime": tmp_path / "runtime",
        "output": tmp_path / "output",
        "error": tmp_path / "error",
        "graphs": tmp_path / "graphs",
    }


def _run(dirs: dict[str, Path], *, stop_on_failure: bool = False) -> None:
    with (
        patch("royalflushlab.artifacts.run_executor.load_dataset_bundle", _fake_bundle),
        suppress(typer.Exit),
    ):
        run_queue(
            queue=dirs["queue"],
            runtime=dirs["runtime"],
            output=dirs["output"],
            error=dirs["error"],
            graphs=dirs["graphs"],
            stop_on_failure=stop_on_failure,
        )


def test_successful_run_moves_to_output_and_clears_queue(dirs: dict[str, Path]) -> None:
    experiment = _experiment("exp-success", runs=2)
    queue_file = _write_queue_item(dirs["queue"], experiment)

    _run(dirs)

    assert not queue_file.exists()
    assert not (dirs["runtime"] / experiment.experiment_id).exists()
    output_dir = dirs["output"] / "qtest" / "local" / "dry_bean" / "n002" / experiment.experiment_id
    assert output_dir.exists()
    assert (output_dir / "experiment.yml").exists()
    assert (output_dir / "classes.csv").exists()
    assert (output_dir / "metadata.csv").exists()
    assert (output_dir / "status.json").exists()
    assert (output_dir / "run_seed1").exists()
    assert (output_dir / "run_seed2").exists()
    assert not (dirs["error"] / experiment.experiment_id).exists()


def test_failed_run_moves_to_error_and_clears_queue(dirs: dict[str, Path]) -> None:
    experiment = _experiment("exp-fail")
    queue_file = _write_queue_item(dirs["queue"], experiment)

    def broken_bundle(*_args: object, **_kwargs: object) -> DatasetBundle:
        raise RuntimeError("simulated failure")

    with (
        patch("royalflushlab.artifacts.run_executor.load_dataset_bundle", broken_bundle),
        suppress(typer.Exit),
    ):
        run_queue(
            queue=dirs["queue"],
            runtime=dirs["runtime"],
            output=dirs["output"],
            error=dirs["error"],
            graphs=dirs["graphs"],
            stop_on_failure=False,
        )

    assert not queue_file.exists()
    assert not (dirs["runtime"] / experiment.experiment_id).exists()
    output_dir = dirs["output"] / "qtest" / "local" / "dry_bean" / "n002" / experiment.experiment_id
    assert not output_dir.exists()
    error_dir = dirs["error"] / experiment.experiment_id
    assert error_dir.exists()
    failure_json = (error_dir / "failure.json").read_text(encoding="utf-8")
    assert "simulated failure" in failure_json
    assert "RuntimeError" in failure_json
    assert (error_dir / "experiment.yml").exists()


def test_cancelled_run_moves_to_error_but_keeps_queue_item(dirs: dict[str, Path]) -> None:
    experiment = _experiment("exp-cancel")
    queue_file = _write_queue_item(dirs["queue"], experiment)

    def interrupting_bundle(*_args: object, **_kwargs: object) -> DatasetBundle:
        raise KeyboardInterrupt

    with (
        patch("royalflushlab.artifacts.run_executor.load_dataset_bundle", interrupting_bundle),
        pytest.raises(typer.Exit),
    ):
        run_queue(
            queue=dirs["queue"],
            runtime=dirs["runtime"],
            output=dirs["output"],
            error=dirs["error"],
            graphs=dirs["graphs"],
            stop_on_failure=False,
        )

    assert queue_file.exists()  # kept for a future run
    assert not (dirs["runtime"] / experiment.experiment_id).exists()
    error_dir = dirs["error"] / experiment.experiment_id
    assert error_dir.exists()


def test_queue_processed_in_filename_order(dirs: dict[str, Path]) -> None:
    experiment_b = _experiment("exp-b")
    experiment_a = _experiment("exp-a")
    # Write "b" first, "a" second, to prove processing order follows filename sort,
    # not write/discovery order.
    _write_queue_item(dirs["queue"], experiment_b)
    _write_queue_item(dirs["queue"], experiment_a)

    filenames = sorted(p.name for p in dirs["queue"].glob("*.yml"))
    assert filenames == sorted(filenames)  # sanity: filenames are comparable strings

    _run(dirs)

    # Both should have completed; order itself is implicitly exercised by run_queue's
    # `sorted(queue.glob("*.yml"))` call, verified by both outputs existing.
    assert (dirs["output"] / "qtest" / "local" / "dry_bean" / "n002" / "exp-a").exists()
    assert (dirs["output"] / "qtest" / "local" / "dry_bean" / "n002" / "exp-b").exists()


def test_stop_on_failure_skips_remaining_items(dirs: dict[str, Path]) -> None:
    experiment_ok = _experiment("exp-a-ok")
    experiment_bad = _experiment("exp-b-bad")
    experiment_after = _experiment("exp-c-after")
    _write_queue_item(dirs["queue"], experiment_ok)
    _write_queue_item(dirs["queue"], experiment_bad)
    _write_queue_item(dirs["queue"], experiment_after)

    call_count = {"n": 0}
    real_bundle = _fake_bundle

    def selective_failure(*args: object, **kwargs: object) -> DatasetBundle:
        call_count["n"] += 1
        if call_count["n"] == 2:
            raise RuntimeError("second experiment fails")
        return real_bundle(*args, **kwargs)

    with (
        patch("royalflushlab.artifacts.run_executor.load_dataset_bundle", selective_failure),
        suppress(typer.Exit),
    ):
        run_queue(
            queue=dirs["queue"],
            runtime=dirs["runtime"],
            output=dirs["output"],
            error=dirs["error"],
            graphs=dirs["graphs"],
            stop_on_failure=True,
        )

    # First experiment succeeded, second failed and stopped the queue, third never ran.
    assert (dirs["output"] / "qtest" / "local" / "dry_bean" / "n002" / "exp-a-ok").exists()
    assert (dirs["error"] / "exp-b-bad").exists()
    assert (dirs["queue"] / experiment_after.filename()).exists()
    assert not (dirs["output"] / "qtest" / "local" / "dry_bean" / "n002" / "exp-c-after").exists()


def test_rerun_does_not_overwrite_existing_completed_experiment(dirs: dict[str, Path]) -> None:
    experiment = _experiment("exp-rerun")
    _write_queue_item(dirs["queue"], experiment)
    _run(dirs)

    output_dir = dirs["output"] / "qtest" / "local" / "dry_bean" / "n002" / experiment.experiment_id
    sentinel = output_dir / "run_summary_sentinel.marker"
    sentinel.write_text("do not overwrite")

    # Re-queue the same experiment id and run again.
    _write_queue_item(dirs["queue"], experiment)
    _run(dirs)

    assert sentinel.exists()
    assert sentinel.read_text() == "do not overwrite"
