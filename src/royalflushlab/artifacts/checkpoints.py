"""Checkpoint serialization and manifest management.

Stores only ``state_dict`` parameter tensors (no optimizer/RNG/resume
state). Several logical checkpoint kinds may reference the same
``checkpoint_id``/filename; physical files are written at most once per
unique evaluated state (design doc invariant 19).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn

from royalflushlab.artifacts.csv_io import write_csv

FIELDNAMES = [
    "run_id",
    "model_owner_id",
    "checkpoint_kind",
    "checkpoint_id",
    "filename",
    "checkpoint_target",
    "checkpoint_actual",
    "global_round",
    "local_round",
    "consensus_iteration",
    "selection_split",
    "selection_metric_name",
    "selection_metric_value",
]

# Design doc's documented checkpoint_kind values differ from the internal
# budget-field names for two of the four budget kinds.
CHECKPOINT_KIND_BY_BUDGET = {
    "training_examples": "training_work",
    "algorithm_time_seconds": "algorithm_time",
    "communication_bytes": "communication_bytes",
    "message_count": "message_count",
}


@dataclass
class _BestCandidate:
    checkpoint_id: str
    metric_value: float
    state_dict: dict[str, torch.Tensor]
    global_round: int | None
    local_round: int | None
    consensus_iteration: int | None


class CheckpointManager:
    """Tracks physical checkpoint files and the manifest for one run."""

    def __init__(self, checkpoints_dir: Path, run_id: str) -> None:
        self.checkpoints_dir = checkpoints_dir
        self.run_id = run_id
        self.manifest_rows: list[dict[str, Any]] = []
        self._saved_filenames: set[str] = set()
        self._best: dict[str, _BestCandidate] = {}

    def _filename(self, checkpoint_id: str, owner_id: str) -> str:
        return f"checkpoint__{checkpoint_id}__{owner_id}.pt"

    def _ensure_saved(self, checkpoint_id: str, owner_id: str, model: nn.Module) -> str:
        filename = self._filename(checkpoint_id, owner_id)
        if filename not in self._saved_filenames:
            self.checkpoints_dir.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), self.checkpoints_dir / filename)
            self._saved_filenames.add(filename)
        return filename

    def record_budget_checkpoint(
        self,
        *,
        owner_id: str,
        budget_name: str,
        checkpoint_id: str,
        model: nn.Module,
        target: float,
        actual: float,
        global_round: int | None,
        local_round: int | None,
        consensus_iteration: int | None,
    ) -> None:
        """``budget_name`` is the internal budget-field name (e.g. ``training_examples``);
        it is translated to the documented ``checkpoint_kind`` value on write."""
        filename = self._ensure_saved(checkpoint_id, owner_id, model)
        self.manifest_rows.append(
            {
                "run_id": self.run_id,
                "model_owner_id": owner_id,
                "checkpoint_kind": CHECKPOINT_KIND_BY_BUDGET[budget_name],
                "checkpoint_id": checkpoint_id,
                "filename": filename,
                "checkpoint_target": target,
                "checkpoint_actual": actual,
                "global_round": global_round,
                "local_round": local_round,
                "consensus_iteration": consensus_iteration,
                "selection_split": None,
                "selection_metric_name": None,
                "selection_metric_value": None,
            }
        )

    def consider_best(
        self,
        *,
        owner_id: str,
        checkpoint_id: str,
        model: nn.Module,
        validation_f1_macro: float,
        global_round: int | None,
        local_round: int | None,
        consensus_iteration: int | None,
    ) -> None:
        """Update the best candidate for ``owner_id`` if strictly improved.

        An exact tie keeps the earlier candidate (strict ``>`` comparison),
        matching the documented tie-break rule.
        """
        current = self._best.get(owner_id)
        if current is not None and validation_f1_macro <= current.metric_value:
            return
        self._best[owner_id] = _BestCandidate(
            checkpoint_id=checkpoint_id,
            metric_value=validation_f1_macro,
            state_dict={k: v.clone() for k, v in model.state_dict().items()},
            global_round=global_round,
            local_round=local_round,
            consensus_iteration=consensus_iteration,
        )

    def finalize_best(self) -> None:
        for owner_id, candidate in self._best.items():
            filename = self._filename(candidate.checkpoint_id, owner_id)
            if filename not in self._saved_filenames:
                self.checkpoints_dir.mkdir(parents=True, exist_ok=True)
                torch.save(candidate.state_dict, self.checkpoints_dir / filename)
                self._saved_filenames.add(filename)
            self.manifest_rows.append(
                {
                    "run_id": self.run_id,
                    "model_owner_id": owner_id,
                    "checkpoint_kind": "best",
                    "checkpoint_id": candidate.checkpoint_id,
                    "filename": filename,
                    "checkpoint_target": None,
                    "checkpoint_actual": None,
                    "global_round": candidate.global_round,
                    "local_round": candidate.local_round,
                    "consensus_iteration": candidate.consensus_iteration,
                    "selection_split": "validation",
                    "selection_metric_name": "f1_macro",
                    "selection_metric_value": candidate.metric_value,
                }
            )

    def record_last(
        self,
        *,
        owner_id: str,
        checkpoint_id: str,
        model: nn.Module,
        global_round: int | None,
        local_round: int | None,
        consensus_iteration: int | None,
    ) -> None:
        filename = self._ensure_saved(checkpoint_id, owner_id, model)
        self.manifest_rows.append(
            {
                "run_id": self.run_id,
                "model_owner_id": owner_id,
                "checkpoint_kind": "last",
                "checkpoint_id": checkpoint_id,
                "filename": filename,
                "checkpoint_target": None,
                "checkpoint_actual": None,
                "global_round": global_round,
                "local_round": local_round,
                "consensus_iteration": consensus_iteration,
                "selection_split": None,
                "selection_metric_name": None,
                "selection_metric_value": None,
            }
        )

    def best_state_dict(self, owner_id: str) -> dict[str, torch.Tensor] | None:
        candidate = self._best.get(owner_id)
        return candidate.state_dict if candidate else None

    def write_manifest(self, path: Path) -> None:
        write_csv(path, FIELDNAMES, self.manifest_rows)
