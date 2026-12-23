from __future__ import annotations

from pathlib import Path

import pandas as pd

from tests.unit.analysis._helpers import build_experiment, populate_output_tree


def _agent_metrics(tmp_path: Path, algorithm: str) -> pd.DataFrame:
    experiment_dir = populate_output_tree(
        tmp_path, tmp_path / "graphs", build_experiment("exp", algorithm=algorithm), seeds=[1]
    )
    return pd.read_csv(experiment_dir / "run_seed1" / "common" / "agent_metrics.csv")


def test_agents_are_also_scored_on_all_validation_data(tmp_path: Path) -> None:
    rows = _agent_metrics(tmp_path, "local")
    first = rows[(rows["checkpoint_id"] == "e000001") & (rows["metric_name"] == "f1_macro")]
    local = first[first["split"] == "validation"]
    pooled = first[first["split"] == "validation_pooled"]

    assert set(pooled["evaluation_scope"]) == {"global"}
    assert len(pooled) == len(local) == 3
    assert set(pooled["num_samples"]) == {local["num_samples"].sum()}


def test_server_already_uses_pooled_data_and_gets_no_extra_rows(tmp_path: Path) -> None:
    assert set(_agent_metrics(tmp_path, "fedavg")["split"]) == {"validation", "test"}
