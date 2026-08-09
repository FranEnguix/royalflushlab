"""Workload schema: an atomic, validated dataset/model pair."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from royalflushlab.config.errors import ConfigValidationError
from royalflushlab.config.schemas._util import (
    check_keys,
    require_mapping,
    require_str,
    require_unit_interval,
)
from royalflushlab.registries.datasets import get_dataset_info
from royalflushlab.registries.models import get_model_info


@dataclass(frozen=True)
class DatasetConfig:
    name: str
    train_split: float | None
    """Fraction of data used for train/validation vs. test. Required (and
    only meaningful) for datasets without a built-in train/test split."""

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"name": self.name}
        if self.train_split is not None:
            d["train_split"] = self.train_split
        return d

    @classmethod
    def from_dict(cls, raw: Any, *, context: str) -> DatasetConfig:
        mapping = require_mapping(raw, context=context)
        name = require_str(mapping.get("name"), name="name", context=context)
        try:
            info = get_dataset_info(name)
        except KeyError as exc:
            raise ConfigValidationError(
                f"{context}.name '{name}' is not a registered dataset."
            ) from exc

        allowed = {"name"}
        if info.requires_train_split:
            allowed.add("train_split")
        check_keys(mapping, allowed=allowed, required=allowed, context=context)

        train_split: float | None = None
        if info.requires_train_split:
            train_split = require_unit_interval(
                mapping["train_split"],
                name="train_split",
                context=context,
                low_exclusive=True,
                high_exclusive=True,
            )
        return cls(name=name, train_split=train_split)


@dataclass(frozen=True)
class ModelConfig:
    name: str
    dropout: float | None

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"name": self.name}
        if self.dropout is not None:
            d["dropout"] = self.dropout
        return d

    @classmethod
    def from_dict(cls, raw: Any, *, context: str) -> ModelConfig:
        mapping = require_mapping(raw, context=context)
        name = require_str(mapping.get("name"), name="name", context=context)
        get_model_info(name)  # raises ConfigValidationError on invalid identifier

        allowed = {"name", "dropout"}
        check_keys(mapping, allowed=allowed, required={"name"}, context=context)
        dropout: float | None = None
        if "dropout" in mapping:
            dropout = require_unit_interval(
                mapping["dropout"], name="dropout", context=context, high_exclusive=True
            )
        return cls(name=name, dropout=dropout)


@dataclass(frozen=True)
class WorkloadConfig:
    dataset: DatasetConfig
    model: ModelConfig

    def to_dict(self) -> dict[str, Any]:
        return {"dataset": self.dataset.to_dict(), "model": self.model.to_dict()}

    @classmethod
    def from_dict(cls, raw: Any, *, context: str = "workload") -> WorkloadConfig:
        mapping = require_mapping(raw, context=context)
        check_keys(
            mapping, allowed={"dataset", "model"}, required={"dataset", "model"}, context=context
        )
        dataset = DatasetConfig.from_dict(mapping["dataset"], context=f"{context}.dataset")
        model = ModelConfig.from_dict(mapping["model"], context=f"{context}.model")

        dataset_info = get_dataset_info(dataset.name)
        model_info = get_model_info(model.name)
        if model_info.family not in dataset_info.compatible_model_families:
            raise ConfigValidationError(
                f"Invalid dataset/model combination: dataset='{dataset.name}' is compatible "
                f"with {list(dataset_info.compatible_model_families)}, but model='{model.name}' "
                f"belongs to family='{model_info.family}'."
            )
        return cls(dataset=dataset, model=model)

    def feasible_for(self, num_agents: int) -> bool:
        """Coarse expand-time check: is ``num_agents * 10`` plausible for this dataset?"""
        return num_agents * 10 <= get_dataset_info(self.dataset.name).trainable_pool_size
