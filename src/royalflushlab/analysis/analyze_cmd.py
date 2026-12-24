"""Implementation of the ``analyze`` CLI command.

Every comparison table and plot is anchored to a specific budget's
reached checkpoint, never the ``"last"`` checkpoint (still written for
run-completion bookkeeping, see
:mod:`royalflushlab.artifacts.checkpoints`, but never read here) --
different algorithms reach ``"last"`` (every applicable budget crossed)
after wildly different total resource consumption, which makes it an
unfair basis for comparison. See
:func:`royalflushlab.analysis.aggregate.load_budget_run_summary` for the
exact anchoring rule (interval mean for quality metrics, cutoff value for
cumulative/resource metrics).

Output layout:

- ``plots/``: per-cell, per-algorithm plots that are not a cross-algorithm
  quality comparison (round duration, message composition, confusion
  matrices and per-class F1 -- both anchored to the ``training_examples``
  budget-reached checkpoint for a single, consistent choice --
  coalition/neighbour evolution).
- ``by_budget/{budget_name}/{group}/``: the required comparison tables
  plus comparative plots, scoped to one of the four configured budgets,
  using only the data from the beginning of the run up to the point *that
  run's own* budget was reached -- never a run's whole-run/``"last"``
  data, and never a run that never reached this budget. ``group`` is one
  of ``global`` (every algorithm present), ``col_family``/``cowl_family``
  (a DFL family plus the ``fedavg`` baseline), ``col_vs_cowl`` (both DFL
  families together, no baselines), ``baselines``
  (``local``/``centralized``/``fedavg``/``fedprox``), ``co2eq`` (the
  algorithm's own energy/emissions, budget-scoped -- see
  :func:`royalflushlab.analysis.energy_plots.plot_energy_and_emissions`), and
  ``resources`` (RAM/GPU, budget-scoped). With ``--selection``, ``selected``
  is one more group: everything except the variants that were not chosen.
- ``by_budget/{budget_name}/paired/``: seed-by-seed differences and tests
  between each reference and the other algorithms (see
  :mod:`royalflushlab.analysis.paired`), written only with ``--selection`` or
  ``--reference``.
- ``by_budget/{budget_name}/planned/``: the pairs of algorithms that answer the
  study's questions (see :mod:`royalflushlab.analysis.planned`), written for
  every pair that was run.
- ``by_budget/training_examples/progress/``: scores and ranks at 25%, 50%, and
  100% of the training budget.
- ``by_budget/training_examples/partners/``: whether coalitions have more similar
  labels than the other neighbors
  (see :mod:`royalflushlab.analysis.partner_labels`).
- ``by_budget/{budget_name}/network/``: how each algorithm changes with the
  topology and the number of agents (see
  :mod:`royalflushlab.analysis.network_effects`), written only if the project
  has several of either. Everything else is written once per topology.
- ``by_budget/{budget_name}/{group}/summary/``: cross-distribution views
  spanning every distribution swept within one "study" (a group of
  comparison cells sharing everything except ``data_distribution`` --
  see :func:`royalflushlab.analysis.comparison_cell.group_by_study`):
  learning curves (one panel per distribution), a robustness-to-
  heterogeneity plot, and a final-results plot + LaTeX table. Distributions
  are never averaged together, only placed side by side.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path

import kaleido
import typer

from royalflushlab.analysis.aggregate import RunSummary, load_budget_run_summary, load_run_summary
from royalflushlab.analysis.comparison_cell import (
    cell_label,
    distribution_label,
    group_by_study,
    study_label,
)
from royalflushlab.analysis.energy_plots import (
    plot_energy_and_emissions,
    without_incomparable_energy,
)
from royalflushlab.analysis.manifest import write_manifest
from royalflushlab.analysis.network_effects import write_network_effects
from royalflushlab.analysis.paired import write_paired_comparisons
from royalflushlab.analysis.partner_labels import (
    PartnerLabels,
    partner_labels,
    write_partner_labels,
)
from royalflushlab.analysis.planned import write_planned_comparisons, write_progress
from royalflushlab.analysis.plots import (
    plot_coalition_evolution,
    plot_confusion_matrix_heatmap,
    plot_final_results_grouped,
    plot_learning_curves_by_distribution,
    plot_message_composition,
    plot_metric_over_axis,
    plot_neighbor_evolution,
    plot_per_class_f1,
    plot_reached_budget_distribution,
    plot_robustness_to_heterogeneity,
    plot_round_duration,
    plot_worst_vs_mean_agent,
)
from royalflushlab.analysis.progress import (
    PROGRESS_BUDGET,
    PROGRESS_FRACTIONS,
    scores_by_progress,
)
from royalflushlab.analysis.resource_plots import (
    plot_gpu_usage_up_to_budget,
    plot_resource_usage_up_to_budget,
)
from royalflushlab.analysis.scan import ExperimentRecord, scan_project
from royalflushlab.analysis.tables import (
    agent_fairness_table,
    coalition_diagnostics_table,
    communication_efficiency_table,
    final_results_table,
    learning_speed_table,
    predictive_quality_table,
    runtime_sustainability_table,
)
from royalflushlab.analysis.trajectories import (
    BUDGET_AXIS_TITLE,
    BUDGET_X_FIELD,
    async_trajectory,
    budget_reached_x_values,
)
from royalflushlab.analysis.variant_selection import (
    TUNING,
    VARIANT,
    Selection,
    check_final_comparison,
    comparison_members,
    read_selection,
    workload_label,
)
from royalflushlab.config.errors import ConfigValidationError
from royalflushlab.registries.algorithms import (
    ALGORITHM_FAMILIES,
    ALL_BUDGETS,
    aggregation_kind_for_algorithm,
    get_algorithm_info,
)

SUMMARY_METRICS: tuple[str, ...] = ("f1_macro", "balanced_accuracy", "loss")

REQUIRED_TABLES: tuple[tuple[str, object], ...] = (
    ("predictive_quality", predictive_quality_table),
    ("learning_speed", learning_speed_table),
    ("agent_fairness", agent_fairness_table),
    ("communication_efficiency", communication_efficiency_table),
    ("runtime_sustainability", runtime_sustainability_table),
    ("coalition_diagnostics", coalition_diagnostics_table),
)

BUDGET_GROUPS: dict[str, tuple[str, ...] | None] = {
    "global": None,  # every algorithm present in the cell
    "col_family": ALGORITHM_FAMILIES["col_family_with_baseline"],
    "cowl_family": ALGORITHM_FAMILIES["cowl_family_with_baseline"],
    "col_vs_cowl": ALGORITHM_FAMILIES["col_vs_cowl"],
    "baselines": ALGORITHM_FAMILIES["baselines_all"],
}


class _CellContext:
    """Everything already computed for one comparison cell (one
    distribution), cached for the study-level cross-distribution summary
    pass so it never re-reads a run's artifacts twice."""

    __slots__ = ("distribution", "label", "record_by_algorithm")

    def __init__(
        self,
        *,
        label: str,
        distribution: str,
        record_by_algorithm: dict[str, ExperimentRecord],
    ) -> None:
        self.label = label
        self.distribution = distribution
        self.record_by_algorithm = record_by_algorithm


def _applicable_algorithms(
    record_by_algorithm: dict[str, ExperimentRecord], *, budget_name: str
) -> dict[str, ExperimentRecord]:
    """Restricts to algorithms for which ``budget_name`` is an applicable
    budget (e.g. ``local``/``centralized`` never communicate, so they have
    no ``communication_bytes``/``message_count`` trajectory to show)."""
    return {
        name: record
        for name, record in record_by_algorithm.items()
        if budget_name in get_algorithm_info(name).applicable_budgets
    }


def _group_members(
    group_name: str, group_spec: tuple[str, ...] | None, present: dict[str, ExperimentRecord]
) -> dict[str, ExperimentRecord]:
    if group_spec is None:
        return dict(present)
    return {name: present[name] for name in group_spec if name in present}


@dataclass(frozen=True)
class ComparisonScope:
    """What is compared within one study, which has a single workload."""

    groups: dict[str, tuple[str, ...] | None]
    references: tuple[str, ...]
    paired_members: tuple[str, ...]


def _comparison_scope(
    records: list[ExperimentRecord], *, selection: Selection | None, references: tuple[str, ...]
) -> ComparisonScope:
    workload = workload_label(records[0])
    present = sorted({record.experiment.algorithm.name for record in records})
    members = comparison_members(selection, workload, present)
    groups = dict(BUDGET_GROUPS)
    if selection is not None:
        groups["selected"] = members
        chosen = [algorithm["name"] for algorithm in selection.chosen(workload).values()]
        references = tuple(dict.fromkeys([*chosen, *references]))
    for reference in references:
        if reference not in members:
            raise ConfigValidationError(
                f"Reference '{reference}' is not in this comparison ({workload}); available: "
                f"{list(members)}."
            )
    return ComparisonScope(groups=groups, references=references, paired_members=members)


def run_analyze(
    *,
    project: str,
    output_root: Path,
    analysis_seed: int,
    analysis_output: Path,
    selection_path: Path | None = None,
    tuning_path: Path | None = None,
    references: tuple[str, ...] = (),
) -> None:
    for reference in references:
        get_algorithm_info(reference)  # raises ConfigValidationError if unknown
    selection = read_selection(selection_path, kind=VARIANT) if selection_path else None
    tuning = read_selection(tuning_path, kind=TUNING) if tuning_path else None
    records = scan_project(output_root, project)
    if not records:
        typer.echo(
            f"No successful experiments found for project '{project}' under '{output_root}'."
        )
        return

    if selection is not None or tuning is not None:
        check_final_comparison(records, selection=selection, tuning=tuning)
    studies = group_by_study(records)
    scopes = {
        study: _comparison_scope(
            [record for cell in cells.values() for record in cell],
            selection=selection,
            references=references,
        )
        for study, cells in studies.items()
    }

    plots_dir = analysis_output / "plots"
    by_budget_dir = analysis_output / "by_budget"
    written_tables: list[str] = []
    written_plots: list[str] = []
    cell_labels: list[str] = []

    # The by-budget/by-group/by-metric layout below writes far more plots per
    # project than a single flat comparison did; without a persistent kaleido
    # server, plotly launches (and tears down) a fresh Chrome instance for
    # every single write_image() call, which dominates runtime once plot
    # counts run into the hundreds. One shared server for the whole command
    # amortizes that startup cost across every plot.
    kaleido.start_sync_server(silence_warnings=True)
    try:
        with warnings.catch_warnings():
            # plotly always passes a non-empty `headers` kopt (its own
            # default), which the kaleido server harmlessly ignores but warns
            # about on every single write_image() call -- with hundreds of
            # plots per project, that would otherwise flood the command's
            # output.
            warnings.filterwarnings(
                "ignore",
                message="The kopts argument is ignored if using a server.",
                category=UserWarning,
            )
            for study, cells_in_study in studies.items():
                scope = scopes[study]
                study_lbl = study_label(next(iter(cells_in_study.values())))
                contexts: dict[str, _CellContext] = {}

                for cell_records in cells_in_study.values():
                    context = _process_cell(
                        cell_records,
                        analysis_seed=analysis_seed,
                        plots_dir=plots_dir,
                        by_budget_dir=by_budget_dir,
                        written_tables=written_tables,
                        written_plots=written_plots,
                        scope=scope,
                    )
                    cell_labels.append(context.label)
                    contexts[context.distribution] = context

                written_tables.extend(
                    _write_study_summary(
                        study_lbl,
                        contexts=contexts,
                        analysis_seed=analysis_seed,
                        by_budget_dir=by_budget_dir,
                        written_plots=written_plots,
                        groups=scope.groups,
                    )
                )

            network_tables, network_plots = write_network_effects(
                _compared_records(records, selection),
                analysis_seed=analysis_seed,
                by_budget_dir=by_budget_dir,
            )
            written_tables.extend(network_tables)
            written_plots.extend(network_plots)
    finally:
        kaleido.stop_sync_server()

    manifest_path = analysis_output / "analysis_manifest.json"
    write_manifest(
        manifest_path,
        project=project,
        analysis_seed=analysis_seed,
        tables=written_tables,
        plots=written_plots,
        comparison_cells=cell_labels,
    )
    typer.echo(
        f"Wrote {len(written_tables)} table(s) and {len(written_plots)} plot(s) for "
        f"{len(cell_labels)} comparison cell(s) to '{analysis_output}'."
    )


def _compared_records(
    records: list[ExperimentRecord], selection: Selection | None
) -> list[ExperimentRecord]:
    """``records`` without the coalition variants that were not chosen."""
    return [
        r
        for r in records
        if comparison_members(selection, workload_label(r), [r.experiment.algorithm.name])
    ]


def _representative_owner(algo_name: str) -> str:
    if algo_name == "centralized":
        return "centralized"
    if algo_name in ("fedavg", "fedprox"):
        return "server"
    return "a1"


def _process_cell(
    cell_records: list[ExperimentRecord],
    *,
    analysis_seed: int,
    plots_dir: Path,
    by_budget_dir: Path,
    written_tables: list[str],
    written_plots: list[str],
    scope: ComparisonScope,
) -> _CellContext:
    label = cell_label(cell_records)

    record_by_algorithm: dict[str, ExperimentRecord] = {
        record.experiment.algorithm.name: record for record in cell_records
    }
    if len(record_by_algorithm) < len(cell_records):
        typer.echo(
            f"Warning: '{label}' has several experiments for the same algorithm (for example a "
            "parameter sweep). Only the last one of each is analyzed.",
            err=True,
        )

    # Structural/diagnostic plots below are not a cross-algorithm quality
    # *comparison* (round duration, message composition, coalition
    # evolution), so the whole-run "last" checkpoint is an acceptable,
    # purely descriptive anchor for them -- unlike every comparison
    # table/plot, which must never use it (see module docstring).
    runs_by_algorithm = {
        algo_name: [
            load_run_summary(run.run_dir, seed=run.seed, algorithm_name=algo_name)
            for run in record.runs
        ]
        for algo_name, record in record_by_algorithm.items()
    }

    round_duration_path = plots_dir / f"{label}__round_duration_seconds.png"
    plot_round_duration(record_by_algorithm, output_path=round_duration_path)
    written_plots.append(str(round_duration_path))

    message_path = plots_dir / f"{label}__message_composition.png"
    plot_message_composition(record_by_algorithm, output_path=message_path)
    written_plots.append(str(message_path))

    # Confusion matrix / per-class F1 are per-algorithm diagnostic snapshots,
    # not a cross-algorithm ranking -- but still anchored to one specific,
    # consistent budget (training_examples) rather than "last", so the
    # checkpoint used is traceable to a fixed, comparable point for every
    # algorithm rather than each one's own idiosyncratic stopping point.
    for algo_name, record in record_by_algorithm.items():
        if not record.runs:
            continue
        first_run = record.runs[0]
        budget_summary = load_budget_run_summary(
            first_run.run_dir,
            seed=first_run.seed,
            algorithm_name=algo_name,
            budget_name="training_examples",
        )
        if budget_summary is None:
            continue
        owner_id = _representative_owner(algo_name)
        checkpoint_tag = f"checkpoint_{budget_summary.checkpoint_id}"

        confusion_path = plots_dir / f"{label}__{algo_name}__{checkpoint_tag}__confusion_matrix.png"
        plot_confusion_matrix_heatmap(
            first_run.run_dir,
            checkpoint_id=budget_summary.checkpoint_id,
            model_owner_id=owner_id,
            output_path=confusion_path,
        )
        if confusion_path.exists():
            written_plots.append(str(confusion_path))

        per_class_f1_path = plots_dir / f"{label}__{algo_name}__{checkpoint_tag}__per_class_f1.png"
        plot_per_class_f1(
            first_run.run_dir,
            checkpoint_id=budget_summary.checkpoint_id,
            model_owner_id=owner_id,
            output_path=per_class_f1_path,
        )
        if per_class_f1_path.exists():
            written_plots.append(str(per_class_f1_path))

    coalition_path = plots_dir / f"{label}__coalition_evolution.png"
    plot_coalition_evolution(runs_by_algorithm, output_path=coalition_path)
    if coalition_path.exists():
        written_plots.append(str(coalition_path))

    neighbor_path = plots_dir / f"{label}__neighbor_evolution.png"
    plot_neighbor_evolution(record_by_algorithm, output_path=neighbor_path)
    if neighbor_path.exists():
        written_plots.append(str(neighbor_path))

    _write_by_budget_cell_plots(
        label,
        record_by_algorithm=record_by_algorithm,
        by_budget_dir=by_budget_dir,
        analysis_seed=analysis_seed,
        written_tables=written_tables,
        written_plots=written_plots,
        scope=scope,
    )

    return _CellContext(
        label=label,
        distribution=distribution_label(cell_records[0]),
        record_by_algorithm=record_by_algorithm,
    )


def _budget_anchored_runs(
    group_records: dict[str, ExperimentRecord], *, budget_name: str
) -> dict[str, list[RunSummary]]:
    """Builds :func:`royalflushlab.analysis.aggregate.load_budget_run_summary`
    summaries for every run in ``group_records``, dropping any algorithm
    with zero runs that actually reached ``budget_name``."""
    result: dict[str, list[RunSummary]] = {}
    for algo_name, record in group_records.items():
        summaries = [
            summary
            for run in record.runs
            if (
                summary := load_budget_run_summary(
                    run.run_dir, seed=run.seed, algorithm_name=algo_name, budget_name=budget_name
                )
            )
            is not None
        ]
        if summaries:
            result[algo_name] = summaries
    return result


def _write_by_budget_cell_plots(
    label: str,
    *,
    record_by_algorithm: dict[str, ExperimentRecord],
    by_budget_dir: Path,
    analysis_seed: int,
    written_tables: list[str],
    written_plots: list[str],
    scope: ComparisonScope,
) -> None:
    for budget_name in ALL_BUDGETS:
        applicable = _applicable_algorithms(record_by_algorithm, budget_name=budget_name)
        if not applicable:
            continue  # no algorithm in this cell ever has this budget applicable
        budget_dir = by_budget_dir / budget_name
        x_field = BUDGET_X_FIELD[budget_name]
        x_title = BUDGET_AXIS_TITLE[budget_name]

        all_run_dirs = [run.run_dir for record in applicable.values() for run in record.runs]
        cutoffs = budget_reached_x_values(all_run_dirs, budget_name=budget_name)
        elapsed_cutoffs = budget_reached_x_values(
            all_run_dirs, budget_name=budget_name, x_field="algorithm_elapsed_seconds"
        )
        bytes_cutoffs = budget_reached_x_values(
            all_run_dirs, budget_name=budget_name, x_field=BUDGET_X_FIELD["communication_bytes"]
        )
        # Shared across every group below (a group's own subset is just a
        # dict-filter of this), so each run's artifacts are read once.
        applicable_budget_runs, energy_warnings = without_incomparable_energy(
            _budget_anchored_runs(applicable, budget_name=budget_name)
        )
        for message in energy_warnings:
            typer.echo(f"Warning: {label}, {budget_name}: {message}.", err=True)

        for group_name, group_spec in scope.groups.items():
            group_records = _group_members(group_name, group_spec, applicable)
            minimum_members = 1 if group_name == "global" else 2
            if len(group_records) < minimum_members:
                continue
            group_dir = budget_dir / group_name
            group_budget_runs = {
                a: applicable_budget_runs[a] for a in group_records if a in applicable_budget_runs
            }

            if group_budget_runs:
                for table_name, builder in REQUIRED_TABLES:
                    latex = builder(  # type: ignore[operator]
                        label,
                        group_budget_runs,
                        budget_name=budget_name,
                        group_name=group_name,
                        analysis_seed=analysis_seed,
                    )
                    table_path = group_dir / f"{label}__{group_name}__{table_name}.tex"
                    table_path.parent.mkdir(parents=True, exist_ok=True)
                    table_path.write_text(latex, encoding="utf-8")
                    written_tables.append(str(table_path))

                fairness_path = group_dir / f"{label}__{group_name}__worst_vs_mean_agent.png"
                plot_worst_vs_mean_agent(group_budget_runs, output_path=fairness_path)
                if fairness_path.exists():
                    written_plots.append(str(fairness_path))

            communicating = {
                a: r
                for a, r in group_records.items()
                if "communication_bytes" in get_algorithm_info(a).applicable_budgets
            }
            if budget_name == "training_examples" and communicating:
                # Communication cannot be matched between server and
                # decentralized algorithms, so it is shown next to quality.
                sent_path = group_dir / f"{label}__{group_name}__f1_macro_vs_bytes_sent.png"
                plot_metric_over_axis(
                    communicating,
                    metric_name="f1_macro",
                    x_field=BUDGET_X_FIELD["communication_bytes"],
                    x_title="Bytes sent within the training budget",
                    output_path=sent_path,
                    cutoff_by_run=bytes_cutoffs,
                    log_x=True,
                )
                written_plots.append(str(sent_path))

            for metric_name in SUMMARY_METRICS:
                traj_path = group_dir / f"{label}__{group_name}__{metric_name}_vs_{x_field}.png"
                plot_metric_over_axis(
                    group_records,
                    metric_name=metric_name,
                    x_field=x_field,
                    x_title=x_title,
                    output_path=traj_path,
                    cutoff_by_run=cutoffs,
                )
                written_plots.append(str(traj_path))

                reached_path = (
                    group_dir / f"{label}__{group_name}__reached_{metric_name}_distribution.png"
                )
                plot_reached_budget_distribution(
                    group_budget_runs,
                    metric_name=metric_name,
                    budget_name=budget_name,
                    output_path=reached_path,
                )
                if reached_path.exists():
                    written_plots.append(str(reached_path))

        if scope.references:
            paired_tables, paired_plots = write_paired_comparisons(
                label,
                {
                    a: runs
                    for a, runs in applicable_budget_runs.items()
                    if a in scope.paired_members
                },
                references=list(scope.references),
                budget_name=budget_name,
                analysis_seed=analysis_seed,
                output_dir=budget_dir / "paired",
            )
            written_tables.extend(paired_tables)
            written_plots.extend(paired_plots)

        compared = {a: r for a, r in applicable.items() if a in scope.paired_members}
        for new_tables, new_plots in _planned_outputs(
            label,
            compared,
            {a: runs for a, runs in applicable_budget_runs.items() if a in compared},
            elapsed_cutoffs=elapsed_cutoffs,
            budget_name=budget_name,
            budget_dir=budget_dir,
            analysis_seed=analysis_seed,
        ):
            written_tables.extend(new_tables)
            written_plots.extend(new_plots)

        co2_path = budget_dir / "co2eq" / f"{label}__co2eq__energy_emissions.png"
        plot_energy_and_emissions(applicable_budget_runs, output_path=co2_path)
        if co2_path.exists():
            written_plots.append(str(co2_path))

        resources_path = budget_dir / "resources" / f"{label}__resources__resource_usage.png"
        plot_resource_usage_up_to_budget(
            applicable, elapsed_cutoff_by_run=elapsed_cutoffs, output_path=resources_path
        )
        if resources_path.exists():
            written_plots.append(str(resources_path))

        gpu_path = budget_dir / "resources" / f"{label}__resources__gpu_usage.png"
        plot_gpu_usage_up_to_budget(
            applicable, elapsed_cutoff_by_run=elapsed_cutoffs, output_path=gpu_path
        )
        if gpu_path.exists():
            written_plots.append(str(gpu_path))


def _planned_outputs(
    label: str,
    records: dict[str, ExperimentRecord],
    budget_runs: dict[str, list[RunSummary]],
    *,
    elapsed_cutoffs: dict[Path, float],
    budget_name: str,
    budget_dir: Path,
    analysis_seed: int,
) -> list[tuple[list[str], list[str]]]:
    """(table paths, plot paths) of the planned comparisons and, for the training
    budget, of the scores at each share of it and the labels of chosen partners."""
    if budget_name != PROGRESS_BUDGET:
        scores = {
            algorithm: {1.0: {s.seed: {**s.test_metrics, **s.agent_measures} for s in summaries}}
            for algorithm, summaries in budget_runs.items()
        }
        return [
            write_planned_comparisons(
                label,
                scores,
                fractions=(1.0,),
                budget_name=budget_name,
                analysis_seed=analysis_seed,
                output_dir=budget_dir / "planned",
            )
        ]

    progress: dict[str, dict[float, dict[int, dict[str, float]]]] = {}
    labels: dict[str, dict[int, PartnerLabels]] = {}
    for algorithm, record in records.items():
        for run in record.runs:
            for fraction, metrics in scores_by_progress(
                run.run_dir, algorithm_name=algorithm
            ).items():
                progress.setdefault(algorithm, {}).setdefault(fraction, {})[run.seed] = metrics
            if run.run_dir in elapsed_cutoffs and (
                found := partner_labels(run.run_dir, cutoff_seconds=elapsed_cutoffs[run.run_dir])
            ):
                labels.setdefault(algorithm, {})[run.seed] = found
    if not progress:
        return []
    return [
        write_planned_comparisons(
            label,
            progress,
            fractions=PROGRESS_FRACTIONS,
            budget_name=budget_name,
            analysis_seed=analysis_seed,
            output_dir=budget_dir / "planned",
        ),
        write_progress(
            label,
            progress,
            fractions=PROGRESS_FRACTIONS,
            budget_name=budget_name,
            analysis_seed=analysis_seed,
            output_dir=budget_dir / "progress",
        ),
        write_partner_labels(
            label,
            labels,
            budget_name=budget_name,
            analysis_seed=analysis_seed,
            output_dir=budget_dir / "partners",
        ),
    ]


def _write_study_summary(
    study_lbl: str,
    *,
    contexts: dict[str, _CellContext],
    analysis_seed: int,
    by_budget_dir: Path,
    written_plots: list[str],
    groups: dict[str, tuple[str, ...] | None],
) -> list[str]:
    written_tables: list[str] = []
    for budget_name in ALL_BUDGETS:
        x_field = BUDGET_X_FIELD[budget_name]
        x_title = BUDGET_AXIS_TITLE[budget_name]
        budget_dir = by_budget_dir / budget_name

        for group_name, group_spec in groups.items():
            summary_dir = budget_dir / group_name / "summary"
            minimum_members = 1 if group_name == "global" else 2

            # Budget-anchored summaries and trajectory cutoffs for every
            # distribution's group, computed once per group and shared
            # across every metric below (not recomputed per metric).
            group_records_by_distribution: dict[str, dict[str, ExperimentRecord]] = {}
            cutoffs_by_distribution: dict[str, dict[Path, float]] = {}
            budget_runs_by_distribution: dict[str, dict[str, list[RunSummary]]] = {}
            for distribution, context in contexts.items():
                applicable = _applicable_algorithms(
                    context.record_by_algorithm, budget_name=budget_name
                )
                group_records = _group_members(group_name, group_spec, applicable)
                if len(group_records) < minimum_members:
                    continue
                group_records_by_distribution[distribution] = group_records
                run_dirs_all = [
                    run.run_dir for record in group_records.values() for run in record.runs
                ]
                cutoffs_by_distribution[distribution] = budget_reached_x_values(
                    run_dirs_all, budget_name=budget_name
                )
                budget_runs_by_distribution[distribution] = _budget_anchored_runs(
                    group_records, budget_name=budget_name
                )

            for metric_name in SUMMARY_METRICS:
                trajectories_by_distribution: dict[str, dict[str, list]] = {}
                reached_values_by_algo: dict[str, dict[str, list[float]]] = {}

                for distribution, group_records in group_records_by_distribution.items():
                    cutoffs = cutoffs_by_distribution[distribution]
                    panel: dict[str, list] = {}
                    for algo_name, record in group_records.items():
                        run_dirs = [r.run_dir for r in record.runs]
                        points = async_trajectory(
                            run_dirs,
                            metric_name=metric_name,
                            aggregation=aggregation_kind_for_algorithm(algo_name),
                            x_field=x_field,
                            cutoff_by_run=cutoffs,
                        )
                        if points:
                            panel[algo_name] = points

                        values = [
                            s.test_metrics[metric_name]
                            for s in budget_runs_by_distribution[distribution].get(algo_name, [])
                            if metric_name in s.test_metrics
                        ]
                        if values:
                            reached_values_by_algo.setdefault(algo_name, {})[distribution] = values
                    if panel:
                        trajectories_by_distribution[distribution] = panel

                if trajectories_by_distribution:
                    curves_path = (
                        summary_dir
                        / f"{study_lbl}__{group_name}__{metric_name}_learning_curves.png"
                    )
                    plot_learning_curves_by_distribution(
                        trajectories_by_distribution,
                        metric_name=metric_name,
                        x_title=x_title,
                        output_path=curves_path,
                    )
                    written_plots.append(str(curves_path))

                if reached_values_by_algo:
                    robustness_path = (
                        summary_dir / f"{study_lbl}__{group_name}__{metric_name}_robustness.png"
                    )
                    plot_robustness_to_heterogeneity(
                        reached_values_by_algo,
                        metric_name=metric_name,
                        analysis_seed=analysis_seed,
                        output_path=robustness_path,
                    )
                    if robustness_path.exists():
                        written_plots.append(str(robustness_path))

                    final_path = (
                        summary_dir / f"{study_lbl}__{group_name}__{metric_name}_final_results.png"
                    )
                    plot_final_results_grouped(
                        reached_values_by_algo,
                        metric_name=metric_name,
                        analysis_seed=analysis_seed,
                        output_path=final_path,
                    )
                    if final_path.exists():
                        written_plots.append(str(final_path))

                    latex = final_results_table(
                        study_lbl,
                        reached_values_by_algo,
                        metric_name=metric_name,
                        budget_name=budget_name,
                        group_name=group_name,
                        analysis_seed=analysis_seed,
                    )
                    table_path = (
                        summary_dir / f"{study_lbl}__{group_name}__{metric_name}_final_results.tex"
                    )
                    table_path.parent.mkdir(parents=True, exist_ok=True)
                    table_path.write_text(latex, encoding="utf-8")
                    written_tables.append(str(table_path))
    return written_tables
