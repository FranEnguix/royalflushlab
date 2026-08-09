"""Model evaluation service: scalar metrics plus a sparse confusion matrix."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
from sklearn.metrics import confusion_matrix as sk_confusion_matrix
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from royalflushlab.evaluation.metrics import compute_scalar_metrics


@dataclass(frozen=True)
class EvaluationResult:
    metrics: dict[str, float]
    confusion_matrix: np.ndarray
    num_samples: int


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    *,
    features: torch.Tensor,
    labels: torch.Tensor,
    class_ids: Sequence[int],
    loss_fn: nn.Module,
    device: torch.device,
    batch_size: int = 256,
) -> EvaluationResult:
    """Evaluate ``model`` on a full split; does not mutate model training mode
    permanently (restores it on exit)."""
    was_training = model.training
    model.to(device)
    model.eval()

    loader = DataLoader(TensorDataset(features, labels), batch_size=batch_size, shuffle=False)
    predictions: list[torch.Tensor] = []
    total_loss = 0.0
    for batch_features, batch_labels in loader:
        batch_features = batch_features.to(device)
        batch_labels = batch_labels.to(device)
        logits = model(batch_features)
        batch_loss = loss_fn(logits, batch_labels)
        total_loss += float(batch_loss.item()) * batch_features.shape[0]
        predictions.append(logits.argmax(dim=1).cpu())

    if was_training:
        model.train()

    y_pred = torch.cat(predictions).numpy()
    y_true = labels.cpu().numpy()
    mean_loss = total_loss / max(len(labels), 1)

    metrics = compute_scalar_metrics(
        y_true=y_true, y_pred=y_pred, loss=mean_loss, class_ids=class_ids
    )
    matrix = sk_confusion_matrix(y_true, y_pred, labels=list(class_ids))
    return EvaluationResult(metrics=metrics, confusion_matrix=matrix, num_samples=len(labels))
