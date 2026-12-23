"""Local training service: runs local epochs and reports budget-relevant counts.

Mini-batch shuffling and any operator-level randomness (e.g. dropout) are
seeded from the ``data_loader`` substream for ``(owner_id, call_index)``, via
``torch.random.fork_rng`` so no state leaks into or out of other subsystems.
``call_index`` (typically the owner's completed-call counter) lets every
local-training call get its own independent, still fully reproducible draw.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import torch
from torch.utils.data import DataLoader, TensorDataset

from royalflushlab.config.schemas.training import TrainingConfig
from royalflushlab.randomness import data_loader_rng
from royalflushlab.training import timing
from royalflushlab.training.device import synchronized_time
from royalflushlab.training.optim import build_loss, build_optimizer
from royalflushlab.training.proximal import proximal_penalty


@dataclass(frozen=True)
class TrainResult:
    optimizer_steps: int
    training_samples: int


def train_local(
    model: torch.nn.Module,
    *,
    features: torch.Tensor,
    labels: torch.Tensor,
    training: TrainingConfig,
    epochs: int,
    run_seed: int,
    owner_id: str,
    call_index: int,
    device: torch.device,
    proximal_mu: float | None = None,
    proximal_reference: dict[str, torch.Tensor] | None = None,
) -> TrainResult:
    """Train ``model`` in place for ``epochs`` local epochs; return work counts.

    When ``proximal_mu`` and ``proximal_reference`` are both given, adds the
    FedProx proximal term ``(mu / 2) * ||theta - theta_reference||^2`` to the
    loss, per algorithm design; otherwise training is plain local SGD/Adam.
    """
    started = synchronized_time(device, time.perf_counter)
    model.to(device)
    model.train()
    optimizer = build_optimizer(model, training)
    loss_fn = build_loss(training)

    reference: dict[str, torch.Tensor] | None = None
    if proximal_mu is not None and proximal_reference is not None:
        reference = {
            name: tensor.to(device).detach() for name, tensor in proximal_reference.items()
        }

    seed = int(data_loader_rng(run_seed, owner_id, call_index).integers(0, 2**31 - 1))
    generator = torch.Generator()
    generator.manual_seed(seed)
    dataset = TensorDataset(features, labels)
    loader = DataLoader(dataset, batch_size=training.batch_size, shuffle=True, generator=generator)

    optimizer_steps = 0
    training_samples = 0
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        for _ in range(epochs):
            for batch_features, batch_labels in loader:
                batch_features = batch_features.to(device)
                batch_labels = batch_labels.to(device)
                optimizer.zero_grad()
                logits = model(batch_features)
                loss = loss_fn(logits, batch_labels)
                if reference is not None:
                    assert proximal_mu is not None
                    loss = loss + (proximal_mu / 2.0) * proximal_penalty(model, reference)
                loss.backward()
                optimizer.step()
                optimizer_steps += 1
                training_samples += batch_features.shape[0]

    model.eval()
    timing.record(synchronized_time(device, time.perf_counter) - started)
    return TrainResult(optimizer_steps=optimizer_steps, training_samples=training_samples)
