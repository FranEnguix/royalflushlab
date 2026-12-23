"""``rfl run`` with real child processes and a cached dataset (no network)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import typer

from royalflushlab.runner.queue_runner import run_queue
from tests.integration.test_queue_lifecycle import _experiment, _write_queue_item

pytestmark = pytest.mark.real_process


@pytest.fixture
def raw_csv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    path = tmp_path / "home/.cache/royalflushlab/datasets/dry_bean/raw.csv"
    path.parent.mkdir(parents=True)
    rng = np.random.default_rng(0)
    frame = pd.DataFrame(rng.normal(size=(120, 4)), columns=["a", "b", "c", "d"])
    frame["__target__"] = [f"C{i % 3}" for i in range(120)]
    frame.to_csv(path, index=False)
    return path


def _run(tmp_path: Path) -> None:
    run_queue(
        queue=tmp_path / "queue",
        runtime=tmp_path / "runtime",
        output=tmp_path / "output",
        error=tmp_path / "error",
        graphs=tmp_path / "graphs",
        stop_on_failure=False,
    )


def test_every_seed_starts_from_the_same_memory(tmp_path: Path, raw_csv: Path) -> None:
    experiment = _experiment("exp-isolated", runs=2)
    _write_queue_item(tmp_path / "queue", experiment)

    _run(tmp_path)

    output = tmp_path / "output/qtest/local/dry_bean/n002/exp-isolated"
    starting_rss = []
    for seed in (1, 2):
        path = output / f"run_seed{seed}" / "common" / "resource_metrics.csv"
        with path.open(encoding="utf-8") as handle:
            first_row = next(csv.DictReader(handle))
        assert first_row["record_type"] == "run_start"
        starting_rss.append(int(first_row["process_rss_bytes"]))
    assert starting_rss[1] == pytest.approx(starting_rss[0], rel=0.05)


def test_child_failure_is_recorded_with_its_traceback(tmp_path: Path, raw_csv: Path) -> None:
    raw_csv.write_text("a,b\n1,2\n", encoding="utf-8")  # no target column
    _write_queue_item(tmp_path / "queue", _experiment("exp-broken"))

    with pytest.raises(typer.Exit):
        _run(tmp_path)

    failure = json.loads((tmp_path / "error/exp-broken/failure.json").read_text(encoding="utf-8"))
    assert failure["exception_type"] == "KeyError"
    assert "dry_bean.py" in failure["traceback"]
