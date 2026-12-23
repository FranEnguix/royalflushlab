"""Queue execution lifecycle: ``run`` and ``start`` support.

Lifecycle per queued experiment (design doc, "Run command details" table):

- pending: stored in ``queue/``.
- running: copied to ``runtime/{experiment_uuid7}/``.
- completed: runtime directory moved to ``output/...``; queue file removed.
- failed: runtime directory moved to ``error/{experiment_uuid7}/``; queue
  file removed; never appears in ``output/``.
- cancelled/interrupted (``KeyboardInterrupt``): runtime directory moved to
  ``error/{experiment_uuid7}/``; the queue file is **kept** so it runs again
  on the next ``run``/``start``.

Each run seed executes in its own process (see
:mod:`royalflushlab.runner.seed_process`), one at a time.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import typer
import yaml

from royalflushlab.artifacts.classes import write_classes_csv
from royalflushlab.artifacts.metadata import write_metadata_csv
from royalflushlab.artifacts.run_executor import execute_run
from royalflushlab.config.schemas.experiment import ConcreteExperiment
from royalflushlab.runner.seed_process import run_in_new_process
from royalflushlab.runner.status import write_failure, write_status


def _output_path(output_root: Path, experiment: ConcreteExperiment) -> Path:
    return (
        output_root
        / experiment.project.name
        / experiment.algorithm.name
        / experiment.workload.dataset.name
        / f"n{experiment.num_agents:03d}"
        / experiment.experiment_id
    )


def _run_one(
    queue_file: Path,
    *,
    runtime: Path,
    output: Path,
    error: Path,
    graphs: Path,
) -> bool:
    """Run one queued experiment. Returns True on success."""
    raw = yaml.safe_load(queue_file.read_text(encoding="utf-8"))
    experiment = ConcreteExperiment.from_dict(raw)

    runtime_dir = runtime / experiment.experiment_id
    if runtime_dir.exists():
        shutil.rmtree(runtime_dir)
    runtime_dir.mkdir(parents=True)

    final_output_dir = _output_path(output, experiment)
    if final_output_dir.exists():
        typer.echo(
            f"Skipping '{queue_file.name}': output already exists at '{final_output_dir}'.",
            err=True,
        )
        queue_file.unlink()
        shutil.rmtree(runtime_dir, ignore_errors=True)
        return True

    experiment_yaml_path = runtime_dir / "experiment.yml"
    shutil.copy2(queue_file, experiment_yaml_path)

    status_path = runtime_dir / "status.json"
    write_status(status_path, status="running", experiment_id=experiment.experiment_id)

    try:
        classes = None
        for seed in experiment.runtime.seeds():
            run_dir = runtime_dir / f"run_seed{seed}"
            classes = run_in_new_process(
                execute_run, experiment, seed=seed, run_dir=run_dir, graphs_dir=graphs
            )

        assert classes is not None
        write_classes_csv(runtime_dir / "classes.csv", classes)
        write_metadata_csv(
            runtime_dir / "metadata.csv",
            device_policy=experiment.runtime.device,
            resource_sampling_policy="sampled_at_activity_boundaries",
        )
        write_status(status_path, status="completed", experiment_id=experiment.experiment_id)
    except KeyboardInterrupt as exc:
        write_failure(runtime_dir / "failure.json", exc=exc, message="Interrupted by user.")
        write_status(status_path, status="cancelled", experiment_id=experiment.experiment_id)
        error_dir = error / experiment.experiment_id
        if error_dir.exists():
            shutil.rmtree(error_dir)
        shutil.move(str(runtime_dir), str(error_dir))
        # The queue file is deliberately kept so the experiment runs again later.
        raise
    except Exception as exc:
        write_failure(runtime_dir / "failure.json", exc=exc, message=str(exc))
        write_status(status_path, status="failed", experiment_id=experiment.experiment_id)
        error_dir = error / experiment.experiment_id
        if error_dir.exists():
            shutil.rmtree(error_dir)
        shutil.move(str(runtime_dir), str(error_dir))
        queue_file.unlink()
        return False

    final_output_dir.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(runtime_dir), str(final_output_dir))
    queue_file.unlink()
    return True


def run_queue(
    *,
    queue: Path,
    runtime: Path,
    output: Path,
    error: Path,
    graphs: Path,
    stop_on_failure: bool,
) -> None:
    """Process every queued concrete experiment YAML file in filename order."""
    queue.mkdir(parents=True, exist_ok=True)
    runtime.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    error.mkdir(parents=True, exist_ok=True)
    graphs.mkdir(parents=True, exist_ok=True)

    queue_files = sorted(queue.glob("*.yml"))
    if not queue_files:
        typer.echo(f"No queued experiments found in '{queue}'.")
        return

    succeeded = 0
    failed = 0
    for queue_file in queue_files:
        typer.echo(f"Running '{queue_file.name}'...")
        try:
            success = _run_one(
                queue_file, runtime=runtime, output=output, error=error, graphs=graphs
            )
        except KeyboardInterrupt:
            typer.echo(f"Interrupted while running '{queue_file.name}'.", err=True)
            raise typer.Exit(code=130) from None
        if success:
            succeeded += 1
            typer.echo(f"'{queue_file.name}' completed successfully.")
        else:
            failed += 1
            typer.echo(f"'{queue_file.name}' failed; see error/ for details.", err=True)
            if stop_on_failure:
                break

    typer.echo(f"Queue processed: {succeeded} succeeded, {failed} failed.")
    if failed:
        raise typer.Exit(code=1)
