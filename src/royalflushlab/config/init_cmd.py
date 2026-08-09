"""Implementation of the ``init`` CLI command."""

from __future__ import annotations

from importlib import resources
from pathlib import Path

import typer


def _template_text() -> str:
    return (
        resources.files("royalflushlab.config.templates")
        .joinpath("experiment_grid_template.yml")
        .read_text(encoding="utf-8")
    )


def run_init(*, output: Path, force: bool) -> None:
    """Write the authoritative grid template to ``output``.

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
    output.write_text(_template_text(), encoding="utf-8", newline="\n")
    typer.echo(f"Wrote experiment grid template to '{output}'.")
