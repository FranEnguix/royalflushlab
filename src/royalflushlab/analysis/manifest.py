"""Machine-readable manifest of every table/plot produced by ``analyze``."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def write_manifest(
    path: Path,
    *,
    project: str,
    analysis_seed: int,
    tables: list[str],
    plots: list[str],
    comparison_cells: list[str],
) -> None:
    payload: dict[str, Any] = {
        "project": project,
        "analysis_seed": analysis_seed,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "comparison_cells": comparison_cells,
        "tables": tables,
        "plots": plots,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
