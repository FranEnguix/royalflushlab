"""Implementation of the ``select`` and ``tune`` CLI commands."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import typer
import yaml

from royalflushlab.analysis.latex import build_table, escape
from royalflushlab.analysis.scan import scan_project
from royalflushlab.analysis.variant_selection import (
    COALITION_FAMILIES,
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
ALGORITHM_FILE_SUFFIXES = {VARIANT: "selected_algorithms", TUNING: "tuned_algorithms"}


def _rule_display_name(rule: str) -> str:
    """``sim_kappa`` -> ``Sim-κ``."""
    orientation, _, selection = rule.partition("_")
    return f"{orientation.capitalize()}-{ {'kappa': 'κ', 'tau': 'τ'}[selection] }"


def _settings(candidate: RankedCandidate) -> str:
    settings = dict(candidate.algorithm.get("params", {}))
    if "lr" in candidate.algorithm:
        settings["lr"] = candidate.algorithm["lr"]
    return ", ".join(f"{name}={value}" for name, value in settings.items())


def _missing_params_comment(chosen: list[dict[str, Any]]) -> str:
    """A reminder for the algorithms whose communication is set by the network."""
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
        f"{', '.join(names)}.\n# They set the amount of communication and are not chosen. Copy "
        "the expressions from the\n# grid of this project.\n"
    )


def _ranking_table(selection: Selection, workload: str) -> str:
    is_rule = selection.kind == VARIANT
    display = _rule_display_name if is_rule else display_name_for_algorithm
    families = COALITION_FAMILIES if is_rule else ()
    rows = [
        [
            escape(display(c.algorithm["name"])),
            escape(_settings(c)),
            f"{c.mean_value:.4f}",
            *(f"{c.mean_by_family[family]:.4f}" for family in families),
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
        column_names=[
            "Partner rule" if is_rule else "Algorithm",
            "Settings",
            "Mean F1 macro",
            *({"sacoal": "SACoaL", "sacowal": "SACowaL"}[family] for family in families),
            "Mean rank",
            "Runs",
        ],
        rows=rows,
    )


def _report_rule(workload: str, ranking: tuple[RankedCandidate, ...]) -> None:
    best = ranking[0]
    by_family = ", ".join(f"{family} {mean:.4f}" for family, mean in best.mean_by_family.items())
    typer.echo(
        f"{workload}: {_rule_display_name(best.algorithm['name'])} ({_settings(best)}), mean F1 "
        f"{best.mean_value:.4f} ({by_family}), best of {len(ranking)}"
    )
    for family, mean in best.mean_by_family.items():
        own_best = max(ranking, key=lambda c, family=family: c.mean_by_family[family])  # type: ignore[misc]
        cost = own_best.mean_by_family[family] - mean
        if cost > 0:
            typer.echo(
                f"  {family} alone would do {cost:.4f} better with "
                f"{_rule_display_name(own_best.algorithm['name'])} ({_settings(own_best)})."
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
            if kind == VARIANT:
                _report_rule(workload, ranking)
                continue
            typer.echo(
                f"{workload}: {name} ({_settings(best) or 'no settings'}), mean F1 "
                f"{best.mean_value:.4f}, best of {len(ranking)}"
            )
            rates = rates_by_workload[workload][name]
            if len(rates) > 1 and best.algorithm.get("lr") in rates[:: len(rates) - 1]:
                typer.echo(
                    f"Warning: {workload}: the best learning rate for {name} "
                    f"({best.algorithm['lr']}) is at the end of the list {list(rates)}. "
                    "Extend the list for every algorithm.",
                    err=True,
                )
    typer.echo(f"Wrote the results to '{destination}'.")
