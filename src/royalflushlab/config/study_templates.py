"""The grid of the final comparison, with the values that depend on the dataset."""

from __future__ import annotations

from dataclasses import dataclass
from importlib import resources
from string import Template

FASTEST_DEVICE = "auto       # cuda, else mps, else cpu"
STUDY_MESSAGE_COUNT = 2700
"""90% of the 2 messages per agent and pass that FedAvg sends to 10 agents for 150 passes."""


@dataclass(frozen=True)
class StudyValues:
    model: str
    batch_size: int
    communication_bytes: int
    algorithm_time_seconds: int
    """Measured on an Apple M4 Max, on ``measured_on``."""
    device: str
    measured_on: str
    train_split: float | None = None


STUDY_VALUES: dict[str, StudyValues] = {
    "dry_bean": StudyValues("mlp64_32", 16, 36_000_000, 26, "cpu", "CPU", train_split=0.8),
    "fashion_mnist": StudyValues("cnn_small", 32, 410_000_000, 260, FASTEST_DEVICE, "GPU"),
    "cifar10": StudyValues("resnet8_gn", 32, 840_000_000, 410, FASTEST_DEVICE, "GPU"),
}


def study_grid_text(dataset: str) -> str:
    """The grid for one dataset of :data:`STUDY_VALUES`, as commented YAML."""
    values = STUDY_VALUES[dataset]
    dataset_lines = [f"name: {dataset}"]
    if values.train_split is not None:
        dataset_lines.append(f"train_split: {values.train_split}")
    template = (
        resources.files("royalflushlab.config.templates")
        .joinpath("study_grid_template.yml")
        .read_text(encoding="utf-8")
    )
    return Template(template).substitute(
        dataset=dataset,
        dataset_block="\n".join(" " * 8 + line for line in dataset_lines),
        model=values.model,
        batch_size=values.batch_size,
        communication_bytes=values.communication_bytes,
        message_count=STUDY_MESSAGE_COUNT,
        algorithm_time_seconds=values.algorithm_time_seconds,
        device=values.device,
        measured_on=values.measured_on,
    )
