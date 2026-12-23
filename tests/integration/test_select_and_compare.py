"""``rfl select`` followed by ``rfl analyze --selection`` on hermetic projects."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
from typer.testing import CliRunner, Result

from royalflushlab.cli import app
from tests.unit.analysis._helpers import RING_TOPOLOGY, build_experiment, populate_output_tree

PARAMS = {
    "consensus_iterations": 1,
    "consensus_step_warmup_iterations": 1,
    "bootstrap_epochs": 1,
    "similarity_function": "cosine",
    "intra_coalition_probability": 0.8,
    "kappa": 0.5,
}
VARIANTS = ("sim_sacoal_kappa", "dis_sacoal_kappa")
SELECTION_SEEDS = [101, 102]


def _run(root: Path, name: str, seeds: list[int], *, kappa: float = 0.5) -> None:
    semantic = name in VARIANTS
    populate_output_tree(
        root,
        root / "graphs",
        build_experiment(
            f"exp-{name}",
            algorithm={"name": name, "params": {**PARAMS, "kappa": kappa}} if semantic else name,
            topology=RING_TOPOLOGY if semantic else None,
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


def _analyze(root: Path, selection_root: Path) -> Result:
    return _cli(
        "analyze", "--project", "analyzetest", "--output-root", root,
        "--analysis-output", root / "analysis",
        "--selection", selection_root / "selection" / "selection.json",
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
    _scramble(selection_root, split="validation_pooled", best="dis_sacoal_kappa")
    _scramble(selection_root, split="test", best="sim_sacoal_kappa")
    _scramble(selection_root, split="validation", best="sim_sacoal_kappa")

    result = _select(selection_root)

    assert result.exit_code == 0, result.output
    payload = json.loads((selection_root / "selection" / "selection.json").read_text())
    assert payload["selected"]["sacoal"]["name"] == "dis_sacoal_kappa"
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


def test_final_comparison_uses_only_the_chosen_variant(
    selection_root: Path, tmp_path: Path
) -> None:
    _scramble(selection_root, split="validation_pooled", best="dis_sacoal_kappa")
    assert _select(selection_root).exit_code == 0
    final_root = tmp_path / "final"
    for name in (*VARIANTS, "local", "fedavg"):
        _run(final_root, name, [1, 2, 3])

    result = _analyze(final_root, selection_root)

    assert result.exit_code == 0, result.output
    budget_dir = final_root / "analysis" / "by_budget" / "training_examples"
    (csv_path,) = (budget_dir / "paired").glob("*__paired.csv")
    frame = pd.read_csv(csv_path)
    assert set(frame["reference"]) == {"dis_sacoal_kappa"}
    assert set(frame["other"]) == {"local", "fedavg"}
    assert set(frame["n_seeds"]) == {3}
    assert len(list((budget_dir / "paired").glob("*.png"))) == 6
    assert set(frame["measure"]) == {"at_budget", "interval_mean"}
    at_budget = frame[(frame["measure"] == "at_budget") & (frame["metric_name"] == "f1_macro")]
    differences = [
        _score_at_budget(final_root, "dis_sacoal_kappa", s, "agent_mean")
        - _score_at_budget(final_root, "fedavg", s, "server_model")
        for s in (1, 2, 3)
    ]
    shown = at_budget.set_index("other").loc["fedavg", "mean_difference"]
    assert shown == pytest.approx(sum(differences) / 3)
    (table,) = (budget_dir / "selected").glob("*predictive_quality.tex")
    assert "Dis-SACoaL" in table.read_text(encoding="utf-8")
    assert "Sim-SACoaL" not in table.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    ("seeds", "kappa", "message"),
    [([102, 103], 0.5, "already used"), ([1, 2], 0.9, "parameters other than")],
)
def test_unfair_final_comparison_is_rejected(
    selection_root: Path, tmp_path: Path, seeds: list[int], kappa: float, message: str
) -> None:
    _scramble(selection_root, split="validation_pooled", best="dis_sacoal_kappa")
    assert _select(selection_root).exit_code == 0
    final_root = tmp_path / "final"
    _run(final_root, "dis_sacoal_kappa", seeds, kappa=kappa)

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
