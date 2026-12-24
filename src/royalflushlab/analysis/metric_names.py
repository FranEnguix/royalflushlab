"""Human-readable display names for evaluation metrics, shared by tables and plots."""

from __future__ import annotations

METRIC_DISPLAY_NAMES: dict[str, str] = {
    "f1_macro": "F1 macro",
    "balanced_accuracy": "Balanced accuracy",
    "f1_weighted": "F1 weighted",
    "accuracy": "Accuracy",
    "loss": "Loss",
    "precision_macro": "Precision (macro)",
    "recall_macro": "Recall (macro)",
    "precision_weighted": "Precision (weighted)",
    "recall_weighted": "Recall (weighted)",
    "worst_agent_f1_macro": "Worst agent F1 macro",
    "agent_f1_macro_sd": "SD of F1 macro between agents",
    "model_distance": "Distance between the agents' models",
}


def display_metric_name(metric_name: str) -> str:
    return METRIC_DISPLAY_NAMES.get(metric_name, metric_name)
