"""Unmeasured work that absorbs a process's one-time startup costs."""

from __future__ import annotations

import gc

import torch

from royalflushlab.config.schemas.experiment import ConcreteExperiment
from royalflushlab.data.base import DatasetBundle
from royalflushlab.evaluation.evaluator import evaluate_model
from royalflushlab.models.build import build_model
from royalflushlab.training.local_train import train_local
from royalflushlab.training.optim import build_loss

WARMUP_BATCHES = 20
WARMUP_OWNER_ID = "warmup"


def warm_up(
    experiment: ConcreteExperiment,
    dataset: DatasetBundle,
    *,
    run_seed: int,
    device: torch.device,
) -> None:
    """Train and evaluate a throwaway model of the experiment's architecture.

    The first training step and evaluation in a process load libraries and
    grow memory pools. Doing that here keeps it out of the measured run. The
    model has its own random substreams, so results are unaffected.
    """
    model = build_model(
        experiment.workload.model,
        input_shape=dataset.input_shape,
        num_classes=len(dataset.classes),
        run_seed=run_seed,
        owner_id=WARMUP_OWNER_ID,
    )
    num_samples = WARMUP_BATCHES * experiment.training.batch_size
    train_local(
        model,
        features=dataset.train_features[:num_samples],
        labels=dataset.train_labels[:num_samples],
        training=experiment.algorithm_training,
        epochs=1,
        run_seed=run_seed,
        owner_id=WARMUP_OWNER_ID,
        call_index=0,
        device=device,
    )
    evaluate_model(
        model,
        features=dataset.test_features,
        labels=dataset.test_labels,
        class_ids=[c.class_id for c in dataset.classes],
        loss_fn=build_loss(experiment.training),
        device=device,
    )
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "mps":
        torch.mps.empty_cache()
