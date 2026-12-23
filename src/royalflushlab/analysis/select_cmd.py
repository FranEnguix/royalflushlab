"""Implementation of the ``select`` CLI command."""

from __future__ import annotations

from pathlib import Path

import typer
import yaml

from royalflushlab.analysis.latex import build_table, escape
from royalflushlab.analysis.scan import scan_project
from royalflushlab.analysis.variant_selection import (
    Selection,
    SelectionError,
    select_variants,
    write_selection,
)
from royalflushlab.registries.algorithms import display_name_for_algorithm

SELECTION_FILENAME = "selection.json"


def _ranking_table(selection: Selection, family: str) -> str:
    rows = [
        [
            escape(display_name_for_algorithm(c.algorithm["name"])),
            escape(", ".join(f"{k}={v}" for k, v in c.algorithm.get("params", {}).items())),
            f"{c.mean_rank:.2f}",
            f"{c.mean_value:.4f}",
            str(c.n_blocks),
        ]
        for c in selection.ranking_by_family[family]
    ]
    return build_table(
        caption=(
            f"Variant selection for {family}: macro F1 on pooled validation data, mean over the "
            f"{selection.budget_name} interval. The first row was chosen."
        ),
        label=f"tab:variant-selection-{family}",
        column_names=["Variant", "Parameters", "Mean rank", "Mean F1 macro", "Blocks"],
        rows=rows,
    )


def run_select(
    *, project: str, output_root: Path, budget_name: str, selection_output: Path, force: bool
) -> None:
    selection_path = selection_output / SELECTION_FILENAME
    if selection_path.exists() and not force:
        raise SelectionError(
            f"'{selection_path}' already exists. A choice should stay fixed once made; "
            "use --force to replace it."
        )
    selection = select_variants(
        scan_project(output_root, project), project=project, budget_name=budget_name
    )
    write_selection(selection_path, selection)
    (selection_output / "selected_algorithms.yml").write_text(
        yaml.safe_dump(list(selection.selected.values()), sort_keys=False), encoding="utf-8"
    )
    for family, ranking in selection.ranking_by_family.items():
        (selection_output / f"{family}_ranking.tex").write_text(
            _ranking_table(selection, family), encoding="utf-8"
        )
        best = ranking[0]
        typer.echo(
            f"{family}: {best.algorithm['name']} (mean rank {best.mean_rank:.2f} of "
            f"{len(ranking)} candidates, {best.n_blocks} blocks)"
        )
    typer.echo(f"Wrote the selection to '{selection_output}'.")
