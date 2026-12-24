"""``rfl select`` and ``rfl tune`` followed by ``rfl analyze --selection`` on hermetic projects."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import yaml
from typer.testing import CliRunner, Result

from royalflushlab.cli import app
from tests.unit.analysis._helpers import (
    RING_TOPOLOGY,
    TINY_BUDGETS,
    build_experiment,
    populate_output_tree,
)

PARAMS = {
    "consensus_iterations": 1,
    "consensus_step_warmup_iterations": 1,
    "bootstrap_epochs": 1,
    "similarity_function": "cosine",
    "intra_coalition_probability": 0.8,
    "kappa": 0.5,
}
SIM = ("sim_sacoal_kappa", "sim_sacowal_kappa")
DIS = ("dis_sacoal_kappa", "dis_sacowal_kappa")
VARIANTS = (*SIM, *DIS)
CONTROLS = ("random_sacoal", "random_sacowal")
TOPOLOGY_FREE = ("local", "centralized", "fedavg")
WORKLOAD = "dry_bean__mlp4"
SELECTION_SEEDS = [101, 102]


def _algorithm(name: str, *, kappa: float, lr: float | None) -> dict[str, Any]:
    algorithm: dict[str, Any] = {"name": name}
    if name not in TOPOLOGY_FREE:
        params = {**PARAMS, "kappa": kappa}
        if name in CONTROLS:
            shared = ("consensus_iterations", "consensus_step_warmup_iterations")
            params = {k: PARAMS[k] for k in (*shared, "bootstrap_epochs")}
        if "sacowal" in name:
            del params["consensus_step_warmup_iterations"]
        algorithm["params"] = params
    if lr is not None:
        algorithm["lr"] = lr
    return algorithm


def _run(
    root: Path,
    name: str,
    seeds: list[int],
    *,
    kappa: float = 0.5,
    lr: float | None = None,
    topology: dict[str, Any] = RING_TOPOLOGY,
    iterations: int = 1,
    num_agents: int = 3,
    budgets: dict[str, Any] | None = None,
) -> None:
    algorithm = _algorithm(name, kappa=kappa, lr=lr)
    if "params" in algorithm:
        algorithm["params"]["consensus_iterations"] = iterations
    populate_output_tree(
        root,
        root / "graphs",
        build_experiment(
            f"exp-{name}-{kappa}-{topology['name']}-{num_agents}-{lr}",
            algorithm=algorithm,
            topology=None if name in TOPOLOGY_FREE else topology,
            num_agents=num_agents,
            budgets=budgets,
        ),
        seeds=seeds,
    )


def _cli(*args: str | Path) -> Result:
    return CliRunner().invoke(app, [str(a) for a in args])


def _select(root: Path, *extra: str) -> Result:
    return _cli(
        "select", "--project", "analyzetest", "--output-root", root,
        "--selection-output", root / "selection", *extra,
    )  # fmt: skip


def _analyze(root: Path, selection_root: Path, *extra: str | Path) -> Result:
    return _cli(
        "analyze", "--project", "analyzetest", "--output-root", root,
        "--analysis-output", root / "analysis",
        "--selection", selection_root / "selection" / "selection.json", *extra,
    )  # fmt: skip


@pytest.fixture
def selection_root(tmp_path: Path) -> Path:
    root = tmp_path / "choose"
    for name in VARIANTS:
        _run(root, name, SELECTION_SEEDS)
    return root


def _scramble(root: Path, *, split: str, best: str) -> None:
    """Overwrite one split's scores so that ``best`` clearly leads on it."""
    for path in root.glob("analyzetest/*/*/*/*/run_seed*/common/global_metrics.csv"):
        frame = pd.read_csv(path)
        frame.loc[frame["split"] == split, "metric_value"] = 0.9 if best in str(path) else 0.1
        frame.to_csv(path, index=False)


def _score_at_budget(root: Path, algorithm: str, seed: int, aggregation: str) -> float:
    (run_dir,) = root.glob(f"analyzetest/{algorithm}/*/*/*/run_seed{seed}")
    manifest = pd.read_csv(run_dir / "checkpoints" / "checkpoint_manifest.csv")
    reached = manifest[manifest["checkpoint_kind"] == "training_work"]["checkpoint_id"].iloc[0]
    frame = pd.read_csv(run_dir / "common" / "global_metrics.csv")
    row = frame[
        (frame["checkpoint_id"] == reached)
        & (frame["split"] == "test")
        & (frame["aggregation"] == aggregation)
        & (frame["metric_name"] == "f1_macro")
    ]
    return float(row["metric_value"].iloc[0])


def test_choice_follows_pooled_validation_and_ignores_test_and_local_scores(
    selection_root: Path,
) -> None:
    _scramble(selection_root, split="validation_pooled", best="/dis_")
    _scramble(selection_root, split="test", best="/sim_")
    _scramble(selection_root, split="validation", best="/sim_")

    result = _select(selection_root)

    assert result.exit_code == 0, result.output
    payload = json.loads((selection_root / "selection" / "selection.json").read_text())
    assert {f: a["name"] for f, a in payload["chosen"][WORKLOAD].items()} == {
        "sacoal": "dis_sacoal_kappa",
        "sacowal": "dis_sacowal_kappa",
    }
    assert payload["seeds"] == SELECTION_SEEDS


def test_existing_selection_is_kept_unless_forced(selection_root: Path) -> None:
    assert _select(selection_root).exit_code == 0
    repeated = _select(selection_root)
    assert repeated.exit_code == 1
    assert "already exists" in repeated.output
    assert _select(selection_root, "--force").exit_code == 0


def test_results_without_pooled_validation_must_be_rerun(selection_root: Path) -> None:
    for path in selection_root.glob("analyzetest/*/*/*/*/run_seed*/common/global_metrics.csv"):
        frame = pd.read_csv(path)
        frame[frame["split"] != "validation_pooled"].to_csv(path, index=False)
    result = _select(selection_root)
    assert result.exit_code == 1
    assert "run again" in result.output


def test_final_comparison_uses_only_the_chosen_partner_rule(
    selection_root: Path, tmp_path: Path
) -> None:
    _scramble(selection_root, split="validation_pooled", best="/dis_")
    assert _select(selection_root).exit_code == 0
    final_root = tmp_path / "final"
    for name in (*VARIANTS, *CONTROLS, "local", "fedavg"):
        _run(final_root, name, [1, 2, 3])

    result = _analyze(final_root, selection_root)

    assert result.exit_code == 0, result.output
    budget_dir = final_root / "analysis" / "by_budget" / "training_examples"
    (csv_path,) = (budget_dir / "paired").glob("*__paired.csv")
    frame = pd.read_csv(csv_path)
    assert set(frame["reference"]) == set(DIS)
    assert set(frame["other"]) == {"dis_sacowal_kappa", *CONTROLS, "local", "fedavg"}
    assert set(frame["n_seeds"]) == {3}
    assert len(list((budget_dir / "paired").glob("*.png"))) == 9
    assert set(frame["measure"]) == {"at_budget", "interval_mean"}
    at_budget = frame[(frame["measure"] == "at_budget") & (frame["metric_name"] == "f1_macro")]
    differences = [
        _score_at_budget(final_root, "dis_sacowal_kappa", s, "agent_mean")
        - _score_at_budget(final_root, "fedavg", s, "server_model")
        for s in (1, 2, 3)
    ]
    shown = at_budget.set_index(["reference", "other"]).loc[
        ("dis_sacowal_kappa", "fedavg"), "mean_difference"
    ]
    assert shown == pytest.approx(sum(differences) / 3)
    (table,) = (budget_dir / "selected").glob("*predictive_quality.tex")
    assert "Dis-SACowaL" in table.read_text(encoding="utf-8")
    assert "Sim-SACoaL" not in table.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    ("seeds", "kappa", "message"),
    [([102, 103], 0.5, "already used"), ([1, 2], 0.9, "parameters other than")],
)
def test_unfair_final_comparison_is_rejected(
    selection_root: Path, tmp_path: Path, seeds: list[int], kappa: float, message: str
) -> None:
    _scramble(selection_root, split="validation_pooled", best="/dis_")
    assert _select(selection_root).exit_code == 0
    final_root = tmp_path / "final"
    for name in DIS:
        _run(final_root, name, seeds, kappa=kappa)

    result = _analyze(final_root, selection_root)

    assert result.exit_code == 1
    assert message in result.output
    assert not (final_root / "analysis").exists()


def test_reference_must_be_in_the_comparison(selection_root: Path) -> None:
    result = _cli(
        "analyze", "--project", "analyzetest", "--output-root", selection_root,
        "--reference", "fedavg",
    )  # fmt: skip
    assert result.exit_code == 1
    assert "not in this comparison" in result.output


def _tune(root: Path) -> Result:
    return _cli(
        "tune", "--project", "analyzetest", "--output-root", root,
        "--tuning-output", root / "tuning",
    )  # fmt: skip


@pytest.fixture
def tuning_root(tmp_path: Path) -> Path:
    """Every algorithm at two learning rates, where 0.03 is made the best."""
    root = tmp_path / "tune"
    for name in (*DIS, "fedavg", "centralized"):
        for lr in (0.003, 0.03):
            _run(root, name, SELECTION_SEEDS, lr=lr)
    for split in ("validation", "validation_pooled"):
        _scramble(root, split=split, best="-0.03")
    _scramble(root, split="test", best="-0.003")
    return root


def test_tuning_picks_each_learning_rate_from_validation(tuning_root: Path) -> None:
    result = _tune(tuning_root)

    assert result.exit_code == 0, result.output
    assert "Extend the list" in result.output
    chosen = json.loads((tuning_root / "tuning" / "tuning.json").read_text())["chosen"][WORKLOAD]
    assert {name: a["lr"] for name, a in chosen.items()} == {
        "centralized": 0.03,
        "dis_sacoal_kappa": 0.03,
        "dis_sacowal_kappa": 0.03,
        "fedavg": 0.03,
    }
    entries = yaml.safe_load(
        (tuning_root / "tuning" / f"{WORKLOAD}__tuned_algorithms.yml").read_text()
    )
    assert {"name": "fedavg", "lr": 0.03} in entries


def test_tuning_requires_the_same_learning_rates(tuning_root: Path) -> None:
    _run(tuning_root, "local", SELECTION_SEEDS, lr=0.003)
    result = _tune(tuning_root)
    assert result.exit_code == 1
    assert "same learning rates" in result.output


def test_final_comparison_must_use_the_tuned_settings(
    selection_root: Path, tuning_root: Path, tmp_path: Path
) -> None:
    _scramble(selection_root, split="validation_pooled", best="/dis_")
    assert _select(selection_root).exit_code == 0
    assert _tune(tuning_root).exit_code == 0
    tuning = ("--tuning", tuning_root / "tuning" / "tuning.json")
    final_root = tmp_path / "final"
    for name in DIS:
        _run(final_root, name, [1, 2], lr=0.03)
    _run(final_root, "fedavg", [1, 2], lr=0.03)

    accepted = _analyze(final_root, selection_root, *tuning)
    assert accepted.exit_code == 0, accepted.output
    # Different learning rates must not split the comparison into two cells.
    assert "1 comparison cell(s)" in accepted.output

    _run(final_root, "centralized", [1, 2], lr=0.003)
    rejected = _analyze(final_root, selection_root, *tuning)
    assert rejected.exit_code == 1
    assert "not run as tuned" in rejected.output


COMPLETE = {"source": "generated", "seed_policy": "fixed", "name": "complete"}
NUM_AGENTS = 4  # with 3 agents, a ring is already complete


def _run_on_both(root: Path, name: str, seeds: list[int], *, kappa: float = 0.5) -> None:
    """The dense network needs more pairwise iterations to communicate as much."""
    for topology, iterations in ((RING_TOPOLOGY, 1), (COMPLETE, 2)):
        _run(root, name, seeds, kappa=kappa, topology=topology, iterations=iterations,
             num_agents=NUM_AGENTS)  # fmt: skip


def test_one_partner_rule_is_chosen_over_every_family_and_topology(tmp_path: Path) -> None:
    root = tmp_path / "choose"
    for name in VARIANTS:
        _run_on_both(root, name, SELECTION_SEEDS)
    # Sim is best for SACoaL, but by less than it loses for SACowaL.
    scores = {
        ("sim_sacoal_kappa", "ring"): 0.9,
        ("sim_sacoal_kappa", "complete"): 0.7,
        ("dis_sacoal_kappa", "ring"): 0.8,
        ("dis_sacoal_kappa", "complete"): 0.6,
        ("sim_sacowal_kappa", "ring"): 0.5,
        ("sim_sacowal_kappa", "complete"): 0.3,
        ("dis_sacowal_kappa", "ring"): 0.9,
        ("dis_sacowal_kappa", "complete"): 0.5,
    }
    for path in root.glob("analyzetest/*/*/*/*/run_seed*/common/global_metrics.csv"):
        ((_, score),) = [
            (k, v) for k, v in scores.items() if f"exp-{k[0]}" in str(path) and k[1] in str(path)
        ]
        pd.read_csv(path).assign(metric_value=score).to_csv(path, index=False)

    result = _select(root)

    assert result.exit_code == 0, result.output
    chosen = json.loads((root / "selection" / "selection.json").read_text())
    (best, _) = chosen["rankings"][WORKLOAD]["partner_rule"]
    assert best["algorithm"]["name"] == "dis_kappa"
    assert best["mean_by_family"] == pytest.approx({"sacoal": 0.7, "sacowal": 0.7})
    assert "sacoal alone would do 0.1000 better with Sim" in result.output
    assert best["mean_value"] == pytest.approx(0.7)
    assert best["n_blocks"] == 4 * len(SELECTION_SEEDS)
    entry = (root / "selection" / f"{WORKLOAD}__selected_algorithms.yml").read_text()
    assert "Add consensus_iterations" in entry
    assert [a["name"] for a in yaml.safe_load(entry)] == list(DIS)
    assert "consensus_iterations" not in yaml.safe_load(entry)[0]["params"]

    final_root = tmp_path / "final"
    for name in DIS:
        _run_on_both(final_root, name, [1, 2])
    _run(final_root, "fedavg", [1, 2], num_agents=NUM_AGENTS)
    accepted = _analyze(final_root, root)
    assert accepted.exit_code == 0, accepted.output
    assert "2 comparison cell(s)" in accepted.output


def test_two_values_of_the_same_communication_setting_are_not_tuned(tmp_path: Path) -> None:
    for iterations in (1, 2):
        for name in DIS:
            _run(tmp_path, name, SELECTION_SEEDS, lr=iterations / 100, iterations=iterations)
        for path in tmp_path.glob("analyzetest/*/*/*/*/experiment.yml"):
            raw = yaml.safe_load(path.read_text())
            raw["algorithm"].pop("lr", None)
            path.write_text(yaml.safe_dump(raw))
    result = _select(tmp_path)
    assert result.exit_code == 1
    assert "are not tuned" in result.output


def test_network_effects_are_paired_by_seed(tmp_path: Path) -> None:
    seeds = [1, 2, 3]
    for num_agents in (4, 5):
        _run(tmp_path, "fedavg", seeds, num_agents=num_agents)
        for topology in (RING_TOPOLOGY, COMPLETE):
            _run(tmp_path, "dis_sacowal_kappa", seeds, topology=topology, num_agents=num_agents)

    result = _cli(
        "analyze", "--project", "analyzetest", "--output-root", tmp_path,
        "--analysis-output", tmp_path / "analysis",
    )  # fmt: skip

    assert result.exit_code == 0, result.output
    assert "4 comparison cell(s)" in result.output
    output = tmp_path / "analysis" / "by_budget" / "training_examples" / "network"
    frame = pd.read_csv(output / "dry_bean__mlp4__iid__network_effects.csv")
    frame = frame[frame["metric_name"] == "f1_macro"].set_index(["effect", "algorithm", "fixed"])
    assert set(frame.index) == {
        ("topology", "dis_sacowal_kappa", "4 agents"),
        ("topology", "dis_sacowal_kappa", "5 agents"),
        ("agents", "dis_sacowal_kappa", "Ring"),
        ("agents", "dis_sacowal_kappa", "Complete"),
        ("agents", "fedavg", "No topology"),
    }
    row = frame.loc[("agents", "fedavg", "No topology")]
    assert (row["baseline"], row["other"], row["n_seeds"]) == ("4 agents", "5 agents", 3)

    def score(num_agents: int, seed: int) -> float:
        name = f"exp-fedavg-0.5-ring-{num_agents}-None"
        (metrics,) = tmp_path.glob(
            f"analyzetest/*/*/*/{name}/run_seed{seed}/common/global_metrics.csv"
        )
        manifest = pd.read_csv(metrics.parents[1] / "checkpoints" / "checkpoint_manifest.csv")
        reached = manifest[manifest["checkpoint_kind"] == "training_work"]["checkpoint_id"].iloc[0]
        rows = pd.read_csv(metrics)
        rows = rows[
            (rows["checkpoint_id"] == reached)
            & (rows["split"] == "test")
            & (rows["metric_name"] == "f1_macro")
        ]
        return float(rows["metric_value"].iloc[0])

    expected = sum(score(5, s) - score(4, s) for s in seeds) / len(seeds)
    assert row["mean_difference"] == pytest.approx(expected)
    for effect in ("topology", "agents"):
        assert (output / f"dry_bean__mlp4__iid__f1_macro_by_{effect}.png").stat().st_size > 0
        assert (output / f"dry_bean__mlp4__iid__f1_macro_by_{effect}.tex").exists()


def test_both_families_are_needed_to_choose_a_partner_rule(tmp_path: Path) -> None:
    _run(tmp_path, "dis_sacowal_kappa", SELECTION_SEEDS)
    result = _select(tmp_path)
    assert result.exit_code == 1
    assert "has no sacoal experiments" in result.output


def test_planned_outputs_of_a_final_comparison(tmp_path: Path) -> None:
    seeds = [1, 2, 3]
    # Long enough for coalitions to form and for a score at each share of the budget.
    budgets = {**TINY_BUDGETS, "training_examples": 1500}
    for name in (*DIS, *CONTROLS):
        _run(tmp_path, name, seeds, budgets=budgets)
    result = _cli(
        "analyze", "--project", "analyzetest", "--output-root", tmp_path,
        "--analysis-output", tmp_path / "analysis",
    )  # fmt: skip
    assert result.exit_code == 0, result.output

    budget_dir = tmp_path / "analysis" / "by_budget" / "training_examples"
    (planned_csv,) = (budget_dir / "planned").glob("*__planned.csv")
    planned = pd.read_csv(planned_csv)
    assert set(planned["fraction"]) == {0.25, 0.5, 1.0}
    full = planned[(planned["fraction"] == 1.0) & (planned["metric_name"] == "f1_macro")]
    assert set(zip(full["question"], full["first"], full["second"], strict=True)) == {
        ("consensus_rule", "dis_sacowal_kappa", "dis_sacoal_kappa"),
        ("partner_choice", "dis_sacoal_kappa", "random_sacoal"),
        ("partner_choice", "dis_sacowal_kappa", "random_sacowal"),
    }
    row = full.set_index(["first", "second"]).loc[("dis_sacowal_kappa", "dis_sacoal_kappa")]
    expected = [
        _score_at_budget(tmp_path, "dis_sacowal_kappa", s, "agent_mean")
        - _score_at_budget(tmp_path, "dis_sacoal_kappa", s, "agent_mean")
        for s in seeds
    ]
    assert row["mean_difference"] == pytest.approx(sum(expected) / 3)
    (partners_csv,) = (budget_dir / "partners").glob("*__partner_labels.csv")
    # The controls have every neighbor in the coalition, so there is nothing to compare.
    assert set(pd.read_csv(partners_csv)["algorithm"]) == set(DIS)
    for kind in ("planned", "partners", "progress"):
        for path in (*(budget_dir / kind).glob("*.png"), *(budget_dir / kind).glob("*.tex")):
            assert path.stat().st_size > 0
    assert list((budget_dir / "progress").glob("*__f1_macro_by_progress.tex"))


def test_control_needs_the_initial_training_of_the_chosen_rule(
    selection_root: Path, tmp_path: Path
) -> None:
    assert _select(selection_root).exit_code == 0
    chosen = json.loads((selection_root / "selection" / "selection.json").read_text())
    names = [a["name"] for a in chosen["chosen"][WORKLOAD].values()]
    final_root = tmp_path / "final"
    for name in (*names, "random_sacoal"):
        _run(final_root, name, [1, 2])
    (path,) = final_root.glob("analyzetest/random_sacoal/*/*/*/experiment.yml")
    raw = yaml.safe_load(path.read_text())
    raw["algorithm"]["params"]["bootstrap_epochs"] = 2
    path.write_text(yaml.safe_dump(raw))

    result = _analyze(final_root, selection_root)

    assert result.exit_code == 1
    assert "same initial training" in result.output
