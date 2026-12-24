"""The controls keep the initial training and draw partners at random."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pandas as pd
import pytest

from tests.unit.analysis._helpers import build_experiment, populate_output_tree

COMPLETE = {"source": "generated", "seed_policy": "fixed", "name": "complete"}
BUDGETS = {
    "training_examples": 6000,
    "algorithm_time_seconds": 0.001,
    "communication_bytes": 1,
    "message_count": 1,
}


@pytest.mark.parametrize("family", ["sacoal", "sacowal"])
def test_control_trains_first_and_uses_every_partner_alike(tmp_path: Path, family: str) -> None:
    params = {"consensus_iterations": 6, "bootstrap_epochs": 1}
    if family == "sacoal":
        params["consensus_step_warmup_iterations"] = 1
    experiment = build_experiment(
        "exp",
        algorithm={"name": f"random_{family}", "params": params},
        topology=COMPLETE,
        num_agents=4,
        budgets=BUDGETS,
    )
    run_dir = populate_output_tree(tmp_path, tmp_path / "g", experiment, seeds=[1]) / "run_seed1"

    messages = pd.read_csv(run_dir / "communication" / "messages.csv")
    models = messages[messages["type"] == "mlp4"]
    assert (models["topic"] == "semantic_bootstrap").sum() == 12
    exchanges = models[models["topic"] == "consensus_exchange"].iloc[::2]
    counts = Counter(zip(exchanges["sender"], exchanges["recipient"], strict=True))
    expected = len(exchanges) / 12
    assert len(counts) == 12
    assert all(0.6 * expected < count < 1.4 * expected for count in counts.values())
    coalitions = pd.read_csv(run_dir / "coalition" / "coalitions.csv")
    assert all(json.loads(out) == [] for out in coalitions["out_coalition_agents_json"])
    distances = pd.read_csv(run_dir / "common" / "model_distance.csv")["relative_distance"]
    assert distances.iloc[0] == pytest.approx(0, abs=1e-6)  # shared starting weights
    assert distances.iloc[-1] > 0
