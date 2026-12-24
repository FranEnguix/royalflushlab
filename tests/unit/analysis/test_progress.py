from __future__ import annotations

from pathlib import Path

import pytest

from royalflushlab.analysis.planned import compare_planned, planned_pairs
from royalflushlab.analysis.progress import scores_by_progress
from royalflushlab.artifacts.csv_io import write_csv


def _write_run(run_dir: Path, examples: list[int], *, budget: int) -> None:
    ids = [f"e{i}" for i in range(len(examples))]
    write_csv(
        run_dir / "checkpoints" / "checkpoint_manifest.csv",
        ["checkpoint_kind", "checkpoint_id", "checkpoint_target"],
        [
            {
                "checkpoint_kind": "training_work",
                "checkpoint_id": ids[-1],
                "checkpoint_target": budget,
            }
        ],
    )
    write_csv(
        run_dir / "common" / "timings.csv",
        ["record_type", "checkpoint_id", "cumulative_training_samples"],
        [
            {"record_type": "evaluation", "checkpoint_id": i, "cumulative_training_samples": x}
            for i, x in zip(ids, examples, strict=True)
        ],
    )
    write_csv(
        run_dir / "common" / "global_metrics.csv",
        ["checkpoint_id", "split", "aggregation", "metric_name", "metric_value"],
        [
            {
                "checkpoint_id": i,
                "split": "test",
                "aggregation": aggregation,
                "metric_name": "f1_macro",
                "metric_value": x / 1000 - (0.01 if aggregation == "agent_min" else 0),
            }
            for i, x in zip(ids, examples, strict=True)
            for aggregation in ("agent_mean", "agent_min")
        ],
    )


def test_scores_come_from_the_nearest_evaluation(tmp_path: Path) -> None:
    _write_run(tmp_path, [0, 90, 240, 270, 510, 1005], budget=1000)
    scores = scores_by_progress(tmp_path, algorithm_name="acol")
    assert {f: s["f1_macro"] for f, s in scores.items()} == {0.25: 0.24, 0.5: 0.51, 1.0: 1.005}
    assert scores[0.5]["worst_agent_f1_macro"] == pytest.approx(0.5)


def test_a_share_without_a_close_evaluation_is_left_out(tmp_path: Path) -> None:
    _write_run(tmp_path, [0, 400, 1000], budget=1000)
    assert set(scores_by_progress(tmp_path, algorithm_name="acol")) == {1.0}


def test_planned_pairs_differ_in_one_thing() -> None:
    pairs = planned_pairs(
        ["col", "cowl", "acol", "acowl", "sim_sacoal_tau", "sim_sacowal_tau", "random_sacoal"]
    )
    assert pairs == {
        "consensus_rule": [
            ("cowl", "col"),
            ("acowl", "acol"),
            ("sim_sacowal_tau", "sim_sacoal_tau"),
        ],
        "partner_choice": [
            ("sim_sacoal_tau", "acol"),
            ("sim_sacoal_tau", "random_sacoal"),
            ("sim_sacowal_tau", "acowl"),
        ],
        "initial_training": [("random_sacoal", "acol")],
    }


def test_holm_correction_is_per_share_of_the_budget() -> None:
    seeds = range(8)
    gains = {"cowl": 0.2, "col": 0.1, "acowl": 0.2, "acol": 0.1}
    scores = {
        name: {f: {s: {"f1_macro": gain * (1 + s / 100)} for s in seeds} for f in (0.5, 1.0)}
        for name, gain in gains.items()
    }
    results = compare_planned(
        scores,
        question="consensus_rule",
        pairs=[("cowl", "col"), ("acowl", "acol")],
        metric_name="f1_macro",
        fractions=(0.5, 1.0),
        analysis_seed=0,
    )
    assert len(results) == 4
    for result in results:
        assert result.p_value == pytest.approx(2 / 2**8)
        assert result.p_holm == pytest.approx(2 * result.p_value)
