from __future__ import annotations

from pathlib import Path

import pytest

from royalflushlab.analysis.partner_labels import (
    PartnerLabels,
    compare_partner_labels,
    partner_labels,
)
from royalflushlab.artifacts.csv_io import json_field, write_csv


def _write_run(run_dir: Path, coalitions: list[tuple[float, list[str], list[str]]]) -> None:
    """a1 and a2 hold only class 0, a3 only class 1."""
    write_csv(
        run_dir / "common" / "data_partition.csv",
        ["partition_scope", "agent_id", "split", "class_id", "num_samples"],
        [
            {
                "partition_scope": "agent",
                "agent_id": agent,
                "split": "train",
                "class_id": class_id,
                "num_samples": 10 if (agent == "a3") == (class_id == 1) else 0,
            }
            for agent in ("a1", "a2", "a3")
            for class_id in (0, 1)
        ],
    )
    write_csv(
        run_dir / "coalition" / "coalitions.csv",
        [
            "agent_id",
            "algorithm_elapsed_seconds",
            "intra_coalition_agents_json",
            "out_coalition_agents_json",
        ],
        [
            {
                "agent_id": "a1",
                "algorithm_elapsed_seconds": start,
                "intra_coalition_agents_json": json_field(intra),
                "out_coalition_agents_json": json_field(out),
            }
            for start, intra, out in coalitions
        ],
    )


def test_a_coalition_counts_for_as_long_as_it_lasted(tmp_path: Path) -> None:
    _write_run(tmp_path, [(0.0, ["a2"], ["a3"]), (3.0, ["a3"], ["a2"]), (4.0, ["a2"], ["a3"])])
    # Similar labels for 3 s, different for 1 s; the last change is after the cutoff.
    found = partner_labels(tmp_path, cutoff_seconds=4.0)
    assert found is not None
    assert (found.in_coalition, found.other_neighbors) == pytest.approx((0.25, 0.75))


def test_nothing_to_compare_when_every_neighbor_is_in_the_coalition(tmp_path: Path) -> None:
    _write_run(tmp_path, [(0.0, ["a2", "a3"], [])])
    assert partner_labels(tmp_path, cutoff_seconds=4.0) is None
    assert partner_labels(tmp_path / "missing", cutoff_seconds=4.0) is None


def test_negative_difference_means_more_similar_partners() -> None:
    runs = {seed: PartnerLabels(0.2, 0.5 + seed / 100) for seed in range(6)}
    (result,) = compare_partner_labels({"sim_sacoal_kappa": runs}, analysis_seed=0)
    assert result.mean_difference == pytest.approx(-0.325)
    assert result.p_value == pytest.approx(2 / 2**6)
