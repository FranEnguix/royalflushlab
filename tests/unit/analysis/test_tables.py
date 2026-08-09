from __future__ import annotations

from royalflushlab.analysis.aggregate import RunSummary
from royalflushlab.analysis.tables import (
    NOT_APPLICABLE,
    coalition_diagnostics_table,
    final_results_table,
    predictive_quality_table,
)


def _run_summary(coalition_sizes: dict[str, list[tuple[int, int]]]) -> RunSummary:
    return RunSummary(
        seed=1,
        checkpoint_id="e1",
        aggregation="agent_mean",
        test_metrics={},
        validation_metrics={},
        agent_test_f1_macro={},
        worst_agent=None,
        best_agent=None,
        final_message_count=None,
        final_communication_bytes=None,
        model_bytes=0.0,
        control_bytes=0.0,
        wall_time_seconds=None,
        algorithm_time_seconds=None,
        instrumentation_time_seconds=None,
        training_time_seconds=None,
        max_process_rss_bytes=None,
        max_gpu_memory_allocated_bytes=None,
        max_gpu_memory_reserved_bytes=None,
        energy_kwh=None,
        emissions_kgco2eq=None,
        coalition_sizes=coalition_sizes,
    )


def test_coalition_diagnostics_reduces_to_one_value_per_run() -> None:
    # Run 1 has 2 agents, each with 3 snapshots (many agent/snapshot data points).
    # Run 2 has 1 agent with 1 snapshot. If the table pooled every raw data point
    # into the bootstrap, n would be 7 (2*3 + 1); it must instead be 2 (one
    # value per run), matching "the unit of analysis is one run seed".
    run_1 = _run_summary(
        {
            "a1": [(2, 3), (2, 3), (2, 3)],
            "a2": [(4, 1), (4, 1), (4, 1)],
        }
    )
    run_2 = _run_summary({"a1": [(10, 10)]})

    table = coalition_diagnostics_table(
        "cell",
        {"sim_sacoal_kappa": [run_1, run_2]},
        budget_name="training_examples",
        group_name="global",
        analysis_seed=0,
    )
    assert "(n=2)" in table
    assert "(n=7)" not in table


def test_coalition_diagnostics_skips_algorithms_with_no_coalition_data() -> None:
    non_coalition_run = _run_summary({})
    table = coalition_diagnostics_table(
        "cell",
        {"fedavg": [non_coalition_run]},
        budget_name="training_examples",
        group_name="global",
        analysis_seed=0,
    )
    assert "no coalition algorithms" in table


def test_predictive_quality_table_uses_algorithm_display_names() -> None:
    run = _run_summary({})
    run.test_metrics["f1_macro"] = 0.9
    table = predictive_quality_table(
        "cell",
        {"sim_sacoal_kappa": [run], "fedavg": [run], "acol": [run]},
        budget_name="training_examples",
        group_name="global",
        analysis_seed=0,
    )
    assert "SACoaL-" in table  # kappa rendered as an escaped/kept unicode char
    assert "FedAvg" in table
    assert "ACoL" in table
    # Raw registry keys must not leak into the rendered table.
    assert "sim_sacoal_kappa" not in table
    assert "fedavg" not in table
    assert "acol" not in table


def test_final_results_table_orders_columns_by_heterogeneity_and_computes_drop() -> None:
    values = {
        "local": {"iid": [0.8, 0.82], "dirichlet_0.1": [0.5, 0.52]},
        "fedavg": {"iid": [0.9, 0.9], "dirichlet_0.1": [0.6, 0.6]},
    }
    table = final_results_table(
        "study",
        values,
        metric_name="f1_macro",
        budget_name="training_examples",
        group_name="global",
        analysis_seed=0,
    )
    # Column order: Algorithm, IID, Dirichlet (least -> most heterogeneous), Drop.
    header_line = table.splitlines()[6]  # after \toprule
    assert header_line.index("IID") < header_line.index("Dirichlet")
    assert header_line.index("Dirichlet") < header_line.index("Drop")
    # fedavg: mean(iid)=0.9, mean(dirichlet_0.1)=0.6 -> drop = 0.3.
    assert "0.3000" in table


def test_final_results_table_missing_distribution_is_not_applicable() -> None:
    # fedavg has no dirichlet_0.1 observations at all in this cell/budget.
    values = {"fedavg": {"iid": [0.9, 0.9]}, "local": {"iid": [0.5], "dirichlet_0.1": [0.3]}}
    table = final_results_table(
        "study",
        values,
        metric_name="f1_macro",
        budget_name="training_examples",
        group_name="global",
        analysis_seed=0,
    )
    lines = [line for line in table.splitlines() if line.startswith("FedAvg")]
    assert len(lines) == 1
    assert NOT_APPLICABLE in lines[0]


def test_final_results_table_orders_multiple_dirichlet_alphas_by_descending_alpha() -> None:
    values = {
        "local": {
            "dirichlet_0.1": [0.4],
            "iid": [0.8],
            "dirichlet_0.5": [0.6],
            "dirichlet_0.3": [0.5],
        }
    }
    table = final_results_table(
        "study",
        values,
        metric_name="f1_macro",
        budget_name="training_examples",
        group_name="global",
        analysis_seed=0,
    )
    header_line = table.splitlines()[6]
    assert (
        header_line.index("IID")
        < header_line.index("0.5")
        < header_line.index("0.3")
        < header_line.index("0.1")
    )
