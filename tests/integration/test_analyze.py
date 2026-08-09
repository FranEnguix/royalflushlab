"""End-to-end ``analyze`` CLI test: tables, plots, and manifest from a
hermetic multi-algorithm, multi-seed project (Phase 9).
"""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image
from typer.testing import CliRunner

from royalflushlab.cli import app
from tests.unit.analysis._helpers import RING_TOPOLOGY, build_experiment, populate_output_tree

runner = CliRunner()


def _build_project(output_root: Path, graphs_dir: Path) -> None:
    populate_output_tree(
        output_root, graphs_dir, build_experiment("exp-local", algorithm="local"), seeds=[1, 2]
    )
    populate_output_tree(
        output_root, graphs_dir, build_experiment("exp-fedavg", algorithm="fedavg"), seeds=[1, 2]
    )
    populate_output_tree(
        output_root,
        graphs_dir,
        build_experiment(
            "exp-sim-sacoal-kappa",
            algorithm={
                "name": "sim_sacoal_kappa",
                "params": {
                    "consensus_iterations": 1,
                    "consensus_step_warmup_iterations": 1,
                    "bootstrap_epochs": 1,
                    "similarity_function": "cosine",
                    "intra_coalition_probability": 0.8,
                    "kappa": 0.5,
                },
            },
            topology=RING_TOPOLOGY,
        ),
        seeds=[1, 2],
    )


def test_analyze_produces_nonempty_tables_plots_and_manifest(tmp_path: Path) -> None:
    output_root = tmp_path / "output"
    graphs_dir = tmp_path / "graphs"
    _build_project(output_root, graphs_dir)

    analysis_output = tmp_path / "analysis"
    result = runner.invoke(
        app,
        [
            "analyze",
            "--project",
            "analyzetest",
            "--output-root",
            str(output_root),
            "--analysis-seed",
            "123",
            "--analysis-output",
            str(analysis_output),
        ],
    )
    assert result.exit_code == 0, result.output

    manifest_path = analysis_output / "analysis_manifest.json"
    assert manifest_path.exists()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["project"] == "analyzetest"
    assert manifest["analysis_seed"] == 123
    assert manifest["tables"]
    assert manifest["plots"]
    assert len(manifest["comparison_cells"]) == 1  # same dataset/model/agents/budgets/distribution

    for table_path_str in manifest["tables"]:
        table_path = Path(table_path_str)
        assert table_path.exists()
        content = table_path.read_text(encoding="utf-8")
        assert content.strip()
        assert r"\begin{table}" in content
        # Algorithm names are rendered as their human-readable display names
        # (e.g. "SACoaL-κ", not the raw registry key "sacoal_k"). The
        # coalition-diagnostics table legitimately has no per-algorithm rows
        # when the tiny smoke budgets never complete a full coalition round.
        if "coalition_diagnostics" not in table_path.name:
            assert "Local" in content or "FedAvg" in content or "SACoaL" in content

    for plot_path_str in manifest["plots"]:
        plot_path = Path(plot_path_str)
        assert plot_path.exists()
        assert plot_path.stat().st_size > 0
        # Every plot file must be openable/readable programmatically.
        with Image.open(plot_path) as image:
            image.verify()


def test_analyze_predictive_quality_table_has_all_three_algorithms(tmp_path: Path) -> None:
    output_root = tmp_path / "output"
    graphs_dir = tmp_path / "graphs"
    _build_project(output_root, graphs_dir)

    analysis_output = tmp_path / "analysis"
    result = runner.invoke(
        app,
        [
            "analyze",
            "--project",
            "analyzetest",
            "--output-root",
            str(output_root),
            "--analysis-seed",
            "123",
            "--analysis-output",
            str(analysis_output),
        ],
    )
    assert result.exit_code == 0, result.output

    # The required tables are never "last"-anchored -- they live per
    # (budget, group), not at a top-level "tables/" folder (which no
    # longer exists at all). "global" under training_examples includes
    # every algorithm, since training_examples is applicable to all three.
    global_dir = analysis_output / "by_budget" / "training_examples" / "global"
    predictive_tables = list(global_dir.glob("*predictive_quality.tex"))
    assert len(predictive_tables) == 1
    content = predictive_tables[0].read_text(encoding="utf-8")
    assert "Local" in content
    assert "FedAvg" in content
    assert "SACoaL-" in content  # display name; kappa rendered as a unicode "κ"
    assert "n=2" in content  # both seeds contributed


def test_analyze_missing_project_produces_no_output(tmp_path: Path) -> None:
    analysis_output = tmp_path / "analysis"
    result = runner.invoke(
        app,
        [
            "analyze",
            "--project",
            "no-such-project",
            "--output-root",
            str(tmp_path / "output"),
            "--analysis-output",
            str(analysis_output),
        ],
    )
    assert result.exit_code == 0
    assert not (analysis_output / "analysis_manifest.json").exists()
