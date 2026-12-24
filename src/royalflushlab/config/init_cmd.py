"""Implementation of the ``init`` CLI command."""

from __future__ import annotations

from importlib import resources
from pathlib import Path

import typer

from royalflushlab.config.study_templates import study_grid_text


def _template_text() -> str:
    return (
        resources.files("royalflushlab.config.templates")
        .joinpath("experiment_grid_template.yml")
        .read_text(encoding="utf-8")
    )


def run_init(*, output: Path, force: bool, dataset: str | None = None) -> None:
    """Write a grid template to ``output``.

    Without ``dataset`` this is the general template, and with it the grid of the
    final comparison on that dataset.

    Raises:
        typer.Exit: with a non-zero code if ``output`` already exists and
            ``force`` is not set.
    """
    if output.exists() and not force:
        typer.echo(
            f"Refusing to overwrite existing file '{output}'. Use --force to overwrite.",
            err=True,
        )
        raise typer.Exit(code=1)

    output.parent.mkdir(parents=True, exist_ok=True)
    text = _template_text() if dataset is None else study_grid_text(dataset)
    output.write_text(text, encoding="utf-8", newline="\n")
    typer.echo(f"Wrote experiment grid template to '{output}'.")
