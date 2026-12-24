"""Typer command-line application for Royal Flush Lab.

Both console scripts (``royalflushlab`` and ``rfl``) invoke :func:`main`,
which runs the same Typer application defined here.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from enum import StrEnum
from pathlib import Path

import typer

from royalflushlab import __version__

app = typer.Typer(
    name="royalflushlab",
    help="Reproducible federated-learning experiment platform.",
    no_args_is_help=True,
    add_completion=False,
)


class Budget(StrEnum):
    training_examples = "training_examples"
    algorithm_time_seconds = "algorithm_time_seconds"
    communication_bytes = "communication_bytes"
    message_count = "message_count"


class StudyDataset(StrEnum):
    dry_bean = "dry_bean"
    fashion_mnist = "fashion_mnist"
    cifar10 = "cifar10"


@contextmanager
def _clean_errors() -> Iterator[None]:
    """Show an invalid selection or option as one line instead of a traceback."""
    from royalflushlab.analysis.variant_selection import SelectionError
    from royalflushlab.config.errors import ConfigValidationError

    try:
        yield
    except (SelectionError, ConfigValidationError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(1) from exc


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"royalflushlab {__version__}")
        raise typer.Exit()


@app.callback()
def main_callback(
    version: bool = typer.Option(
        False,
        "--version",
        callback=_version_callback,
        is_eager=True,
        help="Show the Royal Flush Lab version and exit.",
    ),
) -> None:
    """Royal Flush Lab: reproducible federated-learning experiments."""


@app.command()
def init(
    output: Path = typer.Option(
        Path("experiment_grid.yml"),
        "--output",
        "-o",
        help="Path to write the experiment grid template.",
    ),
    force: bool = typer.Option(
        False,
        "--force",
        help="Overwrite an existing file at the output path.",
    ),
    dataset: StudyDataset | None = typer.Option(
        None,
        "--dataset",
        help="Write the grid of the final comparison on this dataset instead.",
    ),
) -> None:
    """Write an experiment grid YAML template to the current directory."""
    from royalflushlab.config.init_cmd import run_init

    run_init(output=output, force=force, dataset=None if dataset is None else dataset.value)


@app.command()
def expand(
    grid: Path = typer.Option(..., "--grid", help="Path to the experiment grid YAML file."),
    queue: Path = typer.Option(
        Path("queue"),
        "--queue",
        help="Queue directory to write concrete experiment YAML files into.",
    ),
    skip_invalid: bool = typer.Option(
        False,
        "--skip-invalid",
        help="Skip invalid combinations instead of failing the whole expansion.",
    ),
) -> None:
    """Expand an experiment grid YAML file into concrete queued experiments."""
    from royalflushlab.config.expand_cmd import run_expand

    run_expand(grid=grid, queue=queue, skip_invalid=skip_invalid)


@app.command()
def run(
    queue: Path = typer.Option(Path("queue"), "--queue", help="Queue directory to process."),
    runtime: Path = typer.Option(Path("runtime"), "--runtime", help="Runtime working directory."),
    output: Path = typer.Option(
        Path("output"), "--output", help="Successful-run output directory."
    ),
    error: Path = typer.Option(Path("error"), "--error", help="Failed/cancelled-run directory."),
    graphs: Path = typer.Option(
        Path("graphs"), "--graphs", help="Shared generated-topology directory."
    ),
    stop_on_failure: bool = typer.Option(
        False,
        "--stop-on-failure",
        help="Stop processing the queue after the first failed experiment.",
    ),
) -> None:
    """Run every queued experiment in filename order."""
    from royalflushlab.runner.queue_runner import run_queue

    run_queue(
        queue=queue,
        runtime=runtime,
        output=output,
        error=error,
        graphs=graphs,
        stop_on_failure=stop_on_failure,
    )


@app.command()
def start(
    grid: Path = typer.Option(..., "--grid", help="Path to the experiment grid YAML file."),
    queue: Path = typer.Option(
        Path("queue"), "--queue", help="Queue directory to write and process."
    ),
    runtime: Path = typer.Option(Path("runtime"), "--runtime", help="Runtime working directory."),
    output: Path = typer.Option(
        Path("output"), "--output", help="Successful-run output directory."
    ),
    error: Path = typer.Option(Path("error"), "--error", help="Failed/cancelled-run directory."),
    graphs: Path = typer.Option(
        Path("graphs"), "--graphs", help="Shared generated-topology directory."
    ),
    skip_invalid: bool = typer.Option(
        False, "--skip-invalid", help="Skip invalid grid combinations."
    ),
    stop_on_failure: bool = typer.Option(
        False, "--stop-on-failure", help="Stop after the first failed experiment."
    ),
) -> None:
    """Expand a grid and immediately run the resulting queue (convenience command)."""
    from royalflushlab.config.expand_cmd import run_expand
    from royalflushlab.runner.queue_runner import run_queue

    run_expand(grid=grid, queue=queue, skip_invalid=skip_invalid)
    run_queue(
        queue=queue,
        runtime=runtime,
        output=output,
        error=error,
        graphs=graphs,
        stop_on_failure=stop_on_failure,
    )


@app.command("gen-graph")
def gen_graph(
    topology: str = typer.Option(..., "--topology", help="complete, ring, or small_world."),
    num_agents: int = typer.Option(..., "--num-agents", help="Number of agents in the graph."),
    seed: int | None = typer.Option(
        None, "--seed", help="Seed for randomized topology generation."
    ),
    k: int | None = typer.Option(None, "--k", help="small_world: each node's ring-lattice degree."),
    p: float | None = typer.Option(None, "--p", help="small_world: rewiring probability."),
    output: Path = typer.Option(
        ..., "--output", help="Directory to write GML/PDF/HTML files into."
    ),
) -> None:
    """Generate a topology graph in GML, PDF, and HTML formats."""
    from royalflushlab.topology.generate import generate_and_render

    generate_and_render(
        topology=topology,
        num_agents=num_agents,
        seed=seed,
        k=k,
        p=p,
        output_dir=output,
    )


@app.command()
def analyze(
    project: str = typer.Option(
        ..., "--project", help="Project name to analyze under the output directory."
    ),
    output_root: Path = typer.Option(
        Path("output"), "--output-root", help="Root output directory containing the project."
    ),
    analysis_seed: int = typer.Option(
        123, "--analysis-seed", help="Seed for deterministic bootstrap resampling."
    ),
    analysis_output: Path = typer.Option(
        Path("analysis"), "--analysis-output", help="Directory to write tables/plots/manifest into."
    ),
    selection: Path | None = typer.Option(
        None,
        "--selection",
        help="selection.json from 'rfl select': compares only the variants with the chosen rule.",
    ),
    tuning: Path | None = typer.Option(
        None,
        "--tuning",
        help="tuning.json from 'rfl tune': requires every algorithm to be run as tuned.",
    ),
    reference: list[str] = typer.Option(
        [],
        "--reference",
        help="Algorithm to compare seed by seed with every other one. Repeatable.",
    ),
) -> None:
    """Summarize successful runs of a project: statistical tables and plots."""
    from royalflushlab.analysis.analyze_cmd import run_analyze

    with _clean_errors():
        run_analyze(
            project=project,
            output_root=output_root,
            analysis_seed=analysis_seed,
            analysis_output=analysis_output,
            selection_path=selection,
            tuning_path=tuning,
            references=tuple(reference),
        )


@app.command()
def select(
    project: str = typer.Option(
        ..., "--project", help="Selection project, run with seeds reserved for this step."
    ),
    output_root: Path = typer.Option(
        Path("output"), "--output-root", help="Root output directory containing the project."
    ),
    budget: Budget = typer.Option(
        Budget.training_examples, "--budget", help="Budget at which variants are compared."
    ),
    selection_output: Path = typer.Option(
        Path("selection"), "--selection-output", help="Directory to write the selection into."
    ),
    force: bool = typer.Option(False, "--force", help="Replace an existing selection."),
) -> None:
    """Choose one partner rule for SACoaL and SACowaL, for each dataset, from validation results."""
    from royalflushlab.analysis.select_cmd import run_choice
    from royalflushlab.analysis.variant_selection import VARIANT

    with _clean_errors():
        run_choice(
            kind=VARIANT,
            project=project,
            output_root=output_root,
            budget_name=budget.value,
            destination=selection_output,
            force=force,
        )


@app.command()
def tune(
    project: str = typer.Option(
        ..., "--project", help="Tuning project, run with seeds reserved for choosing."
    ),
    output_root: Path = typer.Option(
        Path("output"), "--output-root", help="Root output directory containing the project."
    ),
    budget: Budget = typer.Option(
        Budget.training_examples, "--budget", help="Budget at which settings are compared."
    ),
    tuning_output: Path = typer.Option(
        Path("tuning"), "--tuning-output", help="Directory to write the tuned settings into."
    ),
    force: bool = typer.Option(False, "--force", help="Replace existing tuned settings."),
) -> None:
    """Choose every algorithm's learning rate and own parameters from validation results."""
    from royalflushlab.analysis.select_cmd import run_choice
    from royalflushlab.analysis.variant_selection import TUNING

    with _clean_errors():
        run_choice(
            kind=TUNING,
            project=project,
            output_root=output_root,
            budget_name=budget.value,
            destination=tuning_output,
            force=force,
        )


def main() -> None:
    app()


if __name__ == "__main__":
    main()
