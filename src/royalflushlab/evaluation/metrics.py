"""Scalar metric computation with explicit class ordering and zero-division rules.

Implements exactly the nine documented ``metric_name`` values, using
scikit-learn, with every macro/weighted metric computed over the full,
explicit ``class_ids`` ordering (so an unobserved class in a batch still
counts as a zero-support class rather than being silently dropped), and
``0`` substituted for any undefined precision/recall/F1 denominator.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

POOLED_VALIDATION_SPLIT = "validation_pooled"
"""``split`` value for an agent-owned model scored on every agent's validation
data together, where ``validation`` is that agent's own partition only."""

METRIC_NAMES: tuple[str, ...] = (
    "loss",
    "accuracy",
    "balanced_accuracy",
    "precision_macro",
    "recall_macro",
    "f1_macro",
    "precision_weighted",
    "recall_weighted",
    "f1_weighted",
)


def compute_scalar_metrics(
    *,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    loss: float,
    class_ids: Sequence[int],
) -> dict[str, float]:
    labels = list(class_ids)
    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )
    precision_weighted, recall_weighted, f1_weighted, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="weighted", zero_division=0
    )
    return {
        "loss": float(loss),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        # balanced_accuracy = mean per-class recall (recall_macro); sklearn's own
        # balanced_accuracy_score has no `labels` param and drops missing classes.
        "balanced_accuracy": float(recall_macro),
        "precision_macro": float(precision_macro),
        "recall_macro": float(recall_macro),
        "f1_macro": float(f1_macro),
        "precision_weighted": float(precision_weighted),
        "recall_weighted": float(recall_weighted),
        "f1_weighted": float(f1_weighted),
    }
