"""Implementation of the ``expand`` CLI command."""

from __future__ import annotations

import tempfile
from pathlib import Path

import typer
import yaml

from royalflushlab.config.errors import ConfigValidationError
from royalflushlab.config.fairness import fairness_warnings
from royalflushlab.config.grid import expand_grid


def run_expand(*, grid: Path, queue: Path, skip_invalid: bool) -> None:
    """Expand a grid YAML file into concrete queued experiment YAML files.

    Expansion is transactional by default: if any resolved combination is
    invalid, nothing is written to ``queue`` and the full list of invalid
    combinations is reported. With ``skip_invalid``, valid combinations are
    written and every skipped combination is reported, but expansion still
    succeeds.

    Raises:
        typer.Exit: with a non-zero code if the grid file cannot be parsed,
            or (without ``skip_invalid``) if any combination is invalid.
    """
    if not grid.exists():
        typer.echo(f"Grid file '{grid}' does not exist.", err=True)
        raise typer.Exit(code=1)

    try:
        raw = yaml.safe_load(grid.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        typer.echo(f"Failed to parse grid file '{grid}': {exc}", err=True)
        raise typer.Exit(code=1) from exc

    try:
        result = expand_grid(raw)
    except ConfigValidationError as exc:
        typer.echo(f"Invalid grid document: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    if result.skipped and not skip_invalid:
        typer.echo(
            f"Expansion aborted: {len(result.skipped)} invalid combination(s) found. "
            "The queue directory was not modified. Use --skip-invalid to write only the "
            "valid combinations.",
            err=True,
        )
        for label, reason in result.skipped:
            typer.echo(f"  - {label}: {reason}", err=True)
        raise typer.Exit(code=1)

    queue.mkdir(parents=True, exist_ok=True)

    # Write to a staging directory first and move files into place only after
    # every file has been rendered successfully, so a mid-write failure never
    # leaves the queue directory partially populated.
    with tempfile.TemporaryDirectory(dir=queue) as staging_name:
        staging = Path(staging_name)
        staged_files: list[tuple[Path, Path]] = []
        for experiment in result.valid:
            filename = experiment.filename()
            staged_path = staging / filename
            staged_path.write_text(
                yaml.safe_dump(experiment.to_dict(), sort_keys=False, default_flow_style=False),
                encoding="utf-8",
                newline="\n",
            )
            staged_files.append((staged_path, queue / filename))

        for staged_path, final_path in staged_files:
            staged_path.replace(final_path)

    typer.echo(f"Wrote {len(result.valid)} concrete experiment(s) to '{queue}'.")
    for warning in fairness_warnings(result.valid):
        typer.echo(f"Warning: {warning}", err=True)
    if result.skipped:
        typer.echo(f"Skipped {len(result.skipped)} invalid combination(s):")
        for label, reason in result.skipped:
            typer.echo(f"  - {label}: {reason}")
