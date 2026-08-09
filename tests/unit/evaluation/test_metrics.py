from __future__ import annotations

import numpy as np
import pytest

from royalflushlab.evaluation.metrics import compute_scalar_metrics


def test_metrics_match_hand_calculated_values() -> None:
    # true: [0,0,1,1,2], pred: [0,1,1,1,2]
    y_true = np.array([0, 0, 1, 1, 2])
    y_pred = np.array([0, 1, 1, 1, 2])
    metrics = compute_scalar_metrics(y_true=y_true, y_pred=y_pred, loss=0.42, class_ids=[0, 1, 2])

    assert metrics["loss"] == pytest.approx(0.42)
    assert metrics["accuracy"] == pytest.approx(0.8)
    assert metrics["balanced_accuracy"] == pytest.approx(0.8333333, abs=1e-6)
    assert metrics["precision_macro"] == pytest.approx(0.8888889, abs=1e-6)
    assert metrics["recall_macro"] == pytest.approx(0.8333333, abs=1e-6)
    assert metrics["f1_macro"] == pytest.approx(0.8222222, abs=1e-6)
    assert metrics["precision_weighted"] == pytest.approx(0.8666667, abs=1e-6)
    assert metrics["recall_weighted"] == pytest.approx(0.8, abs=1e-6)
    assert metrics["f1_weighted"] == pytest.approx(0.7866667, abs=1e-6)


def test_unobserved_class_counts_as_zero_not_dropped() -> None:
    # Class 2 never appears as true or predicted, but is a valid dataset class
    # (e.g. absent from this particular evaluation batch) and must still be
    # included in the macro average with 0 precision/recall/F1.
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 1, 1, 1])
    metrics = compute_scalar_metrics(y_true=y_true, y_pred=y_pred, loss=0.0, class_ids=[0, 1, 2])
    two_class_metrics = compute_scalar_metrics(
        y_true=y_true, y_pred=y_pred, loss=0.0, class_ids=[0, 1]
    )
    # Including class 2 must strictly lower the macro average versus omitting it.
    assert metrics["f1_macro"] < two_class_metrics["f1_macro"]
    assert metrics["precision_macro"] < two_class_metrics["precision_macro"]
    assert metrics["balanced_accuracy"] < two_class_metrics["balanced_accuracy"]


def test_balanced_accuracy_equals_recall_macro() -> None:
    # balanced_accuracy is defined as mean per-class recall; sklearn's own
    # balanced_accuracy_score cannot take an explicit class_ids ordering, so
    # compute_scalar_metrics must derive it from recall_macro instead.
    y_true = np.array([0, 0, 1, 1, 2])
    y_pred = np.array([0, 1, 1, 1, 2])
    metrics = compute_scalar_metrics(y_true=y_true, y_pred=y_pred, loss=0.0, class_ids=[0, 1, 2])
    assert metrics["balanced_accuracy"] == pytest.approx(metrics["recall_macro"])


def test_perfect_predictions_give_all_ones() -> None:
    y_true = np.array([0, 1, 2, 0, 1, 2])
    y_pred = y_true.copy()
    metrics = compute_scalar_metrics(y_true=y_true, y_pred=y_pred, loss=0.0, class_ids=[0, 1, 2])
    for name in ("accuracy", "balanced_accuracy", "f1_macro", "f1_weighted"):
        assert metrics[name] == pytest.approx(1.0)


def test_metric_names_are_exactly_the_documented_set() -> None:
    from royalflushlab.evaluation.metrics import METRIC_NAMES

    assert set(METRIC_NAMES) == {
        "loss",
        "accuracy",
        "balanced_accuracy",
        "precision_macro",
        "recall_macro",
        "f1_macro",
        "precision_weighted",
        "recall_weighted",
        "f1_weighted",
    }
