"""Implementation of the ``select`` and ``tune`` CLI commands."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import typer
import yaml

from royalflushlab.analysis.latex import build_table, escape
from royalflushlab.analysis.scan import scan_project
from royalflushlab.analysis.variant_selection import (
    TUNING,
    VARIANT,
    RankedCandidate,
    Selection,
    SelectionError,
    group_by_workload,
    learning_rates,
    select_variant,
    tune_algorithms,
    write_selection,
)
from royalflushlab.registries.algorithms import display_name_for_algorithm, get_algorithm_info

FILENAMES = {VARIANT: "selection.json", TUNING: "tuning.json"}
ALGORITHM_FILE_SUFFIXES = {VARIANT: "selected_algorithm", TUNING: "tuned_algorithms"}


def _settings(candidate: RankedCandidate) -> str:
    settings = dict(candidate.algorithm.get("params", {}))
    if "lr" in candidate.algorithm:
        settings["lr"] = candidate.algorithm["lr"]
    return ", ".join(f"{name}={value}" for name, value in settings.items())


def _missing_params_comment(chosen: list[dict[str, Any]]) -> str:
    """A reminder for the algorithms whose communication differed between networks."""
    names = [
        algorithm["name"]
        for algorithm in chosen
        if get_algorithm_info(algorithm["name"]).requires_topology
        and "consensus_iterations" not in algorithm.get("params", {})
    ]
    if not names:
        return ""
    return (
        f"# Add consensus_iterations (and consensus_step_warmup_iterations, if used) to: "
        f"{', '.join(names)}.\n# They differed between networks. Copy the expressions from the "
        "grid of this project.\n"
    )


def _ranking_table(selection: Selection, workload: str) -> str:
    rows = [
        [
            escape(display_name_for_algorithm(c.algorithm["name"])),
            escape(_settings(c)),
            f"{c.mean_value:.4f}",
            f"{c.mean_rank:.2f}",
            str(c.n_blocks),
        ]
        for ranking in selection.rankings[workload].values()
        for c in ranking
    ]
    first = "The first row was" if selection.kind == VARIANT else "Each algorithm's first row was"
    return build_table(
        caption=(
            f"Validation results for {workload}: macro F1 when the {selection.budget_name} budget "
            "was reached, mean over seeds, then over data distributions and networks. "
            f"{first} chosen."
        ),
        label=f"tab:{selection.kind}-ranking-{workload}",
        column_names=["Algorithm", "Settings", "Mean F1 macro", "Mean rank", "Runs"],
        rows=rows,
    )


def run_choice(
    *,
    kind: str,
    project: str,
    output_root: Path,
    budget_name: str,
    destination: Path,
    force: bool,
) -> None:
    path = destination / FILENAMES[kind]
    if path.exists() and not force:
        raise SelectionError(
            f"'{path}' already exists. A choice should stay fixed once made; "
            "use --force to replace it."
        )
    records = scan_project(output_root, project)
    choose = select_variant if kind == VARIANT else tune_algorithms
    selection = choose(records, project=project, budget_name=budget_name)
    write_selection(path, selection)
    rates_by_workload = {w: learning_rates(r) for w, r in group_by_workload(records).items()}
    for workload, groups in selection.rankings.items():
        chosen = list(selection.chosen(workload).values())
        (destination / f"{workload}__{ALGORITHM_FILE_SUFFIXES[kind]}.yml").write_text(
            _missing_params_comment(chosen) + yaml.safe_dump(chosen, sort_keys=False),
            encoding="utf-8",
        )
        (destination / f"{workload}__ranking.tex").write_text(
            _ranking_table(selection, workload), encoding="utf-8"
        )
        for ranking in groups.values():
            best = ranking[0]
            name = best.algorithm["name"]
            typer.echo(
                f"{workload}: {name} ({_settings(best) or 'no settings'}), mean F1 "
                f"{best.mean_value:.4f}, best of {len(ranking)}"
            )
            rates = rates_by_workload[workload][name]
            if (
                kind == TUNING
                and len(rates) > 1
                and best.algorithm.get("lr") in rates[:: len(rates) - 1]
            ):
                typer.echo(
                    f"Warning: {workload}: the best learning rate for {name} "
                    f"({best.algorithm['lr']}) is at the end of the list {list(rates)}. "
                    "Extend the list for every algorithm.",
                    err=True,
                )
    typer.echo(f"Wrote the results to '{destination}'.")
