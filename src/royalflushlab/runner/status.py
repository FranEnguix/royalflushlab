"""Atomic ``status.json``/``failure.json`` writers for the queue lifecycle."""

from __future__ import annotations

import json
import traceback
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    tmp_path.replace(path)


def write_status(
    path: Path, *, status: str, experiment_id: str, extra: dict[str, Any] | None = None
) -> None:
    payload: dict[str, Any] = {
        "experiment_id": experiment_id,
        "status": status,
        "updated_at_utc": datetime.now(UTC).isoformat(),
    }
    if extra:
        payload.update(extra)
    _atomic_write_json(path, payload)


def write_failure(path: Path, *, exc: BaseException | None, message: str) -> None:
    payload: dict[str, Any] = {
        "status": "failed",
        "message": message,
        "finished_at_utc": datetime.now(UTC).isoformat(),
    }
    if exc is not None:
        payload["exception_type"] = type(exc).__name__
        payload["traceback"] = "".join(
            traceback.format_exception(type(exc), exc, exc.__traceback__)
        )
    _atomic_write_json(path, payload)
