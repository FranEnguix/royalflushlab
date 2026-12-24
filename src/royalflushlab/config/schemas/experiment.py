"""Concrete, immutable, fully-resolved experiment configuration schema."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

from royalflushlab.config.schemas._util import check_keys, require_mapping, require_positive_int
from royalflushlab.config.schemas.algorithm import AlgorithmConfig
from royalflushlab.config.schemas.budgets import BudgetsConfig
from royalflushlab.config.schemas.distribution import DataDistributionConfig
from royalflushlab.config.schemas.evaluation_policy import EvaluationPolicy
from royalflushlab.config.schemas.project_runtime import ProjectConfig, RuntimeConfig
from royalflushlab.config.schemas.topology import TopologyConfig
from royalflushlab.config.schemas.training import TrainingConfig
from royalflushlab.config.schemas.workload import WorkloadConfig
from royalflushlab.registries.algorithms import get_algorithm_info

CONCRETE_SCHEMA_VERSION = 1

_ALLOWED = {
    "schema_version",
    "experiment_id",
    "project",
    "runtime",
    "workload",
    "data_distribution",
    "num_agents",
    "training",
    "budgets",
    "topology",
    "algorithm",
    "evaluation_policy",
}
_REQUIRED = _ALLOWED - {"topology"}


@dataclass(frozen=True)
class ConcreteExperiment:
    schema_version: int
    experiment_id: str
    project: ProjectConfig
    runtime: RuntimeConfig
    workload: WorkloadConfig
    data_distribution: DataDistributionConfig
    num_agents: int
    training: TrainingConfig
    budgets: BudgetsConfig
    algorithm: AlgorithmConfig
    evaluation_policy: EvaluationPolicy
    topology: TopologyConfig | None = None

    @property
    def algorithm_training(self) -> TrainingConfig:
        """The training configuration with this algorithm's own learning rate, if it has one."""
        if self.algorithm.lr is None:
            return self.training
        return replace(self.training, lr=self.algorithm.lr)

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "schema_version": self.schema_version,
            "experiment_id": self.experiment_id,
            "project": self.project.to_dict(),
            "runtime": self.runtime.to_dict(),
            "workload": self.workload.to_dict(),
            "data_distribution": self.data_distribution.to_dict(),
            "num_agents": self.num_agents,
            "training": self.training.to_dict(),
            "budgets": self.budgets.to_dict(),
            "algorithm": self.algorithm.to_dict(),
            "evaluation_policy": self.evaluation_policy.to_dict(),
        }
        if self.topology is not None:
            d["topology"] = self.topology.to_dict()
        return d

    @classmethod
    def from_dict(
        cls, raw: Any, *, context: str = "experiment", strict_topology: bool = True
    ) -> ConcreteExperiment:
        """``strict_topology=False`` skips the research-design-smell topology
        checks (e.g. a degenerate small_world config) that only make sense
        when creating a new experiment; see
        :meth:`TopologyConfig.validate_num_agents`. Structural topology
        checks (num_agents, k vs. num_agents) always apply regardless."""
        mapping = require_mapping(raw, context=context)
        check_keys(mapping, allowed=_ALLOWED, required=_REQUIRED, context=context)

        algorithm = AlgorithmConfig.from_normalized(
            mapping["algorithm"], context=f"{context}.algorithm"
        )
        requires_topology = get_algorithm_info(algorithm.name).requires_topology

        topology: TopologyConfig | None = None
        if requires_topology:
            if "topology" not in mapping:
                from royalflushlab.config.errors import ConfigValidationError

                raise ConfigValidationError(
                    f"{context}: algorithm '{algorithm.name}' requires a topology definition."
                )
            topology = TopologyConfig.from_dict(mapping["topology"], context=f"{context}.topology")
        elif "topology" in mapping:
            from royalflushlab.config.errors import ConfigValidationError

            raise ConfigValidationError(
                f"{context}: algorithm '{algorithm.name}' does not use a topology; remove the "
                "'topology' field."
            )

        num_agents = require_positive_int(mapping["num_agents"], name="num_agents", context=context)
        distribution = DataDistributionConfig.from_dict(
            mapping["data_distribution"], context=f"{context}.data_distribution"
        )
        if distribution.num_groups is not None and distribution.num_groups > num_agents:
            from royalflushlab.config.errors import ConfigValidationError

            raise ConfigValidationError(
                f"{context}: {distribution.num_groups} groups need at least as many agents, but "
                f"num_agents is {num_agents}."
            )
        if topology is not None:
            topology.validate_num_agents(
                num_agents, context=f"{context}.topology", strict=strict_topology
            )

        workload = WorkloadConfig.from_dict(mapping["workload"], context=f"{context}.workload")
        if not workload.feasible_for(num_agents):
            from royalflushlab.config.errors import ConfigValidationError

            raise ConfigValidationError(
                f"{context}: num_agents={num_agents} requires at least {num_agents * 10} "
                f"trainable samples (10 per agent), but dataset '{workload.dataset.name}' has "
                "a smaller trainable pool."
            )

        training = TrainingConfig.from_dict(mapping["training"], context=f"{context}.training")
        budgets = BudgetsConfig.from_dict(mapping["budgets"], context=f"{context}.budgets")
        if budgets.training_passes is not None and budgets.training_passes % training.local_epochs:
            from royalflushlab.config.errors import ConfigValidationError

            raise ConfigValidationError(
                f"{context}: training_passes ({budgets.training_passes}) must be a multiple of "
                f"local_epochs ({training.local_epochs}), or synchronous algorithms would train "
                "past the budget."
            )

        return cls(
            schema_version=require_positive_int(
                mapping["schema_version"], name="schema_version", context=context
            ),
            experiment_id=mapping["experiment_id"],
            project=ProjectConfig.from_dict(mapping["project"], context=f"{context}.project"),
            runtime=RuntimeConfig.from_dict(mapping["runtime"], context=f"{context}.runtime"),
            workload=workload,
            data_distribution=distribution,
            num_agents=num_agents,
            training=training,
            budgets=budgets,
            algorithm=algorithm,
            evaluation_policy=EvaluationPolicy(**mapping["evaluation_policy"]),
            topology=topology,
        )

    def filename(self) -> str:
        parts = [self.project.name, f"n{self.num_agents:03d}", self.algorithm.name]
        if self.topology is not None:
            topo_segment = "custom" if self.topology.source == "custom" else self.topology.name
            assert topo_segment is not None
            parts.append(topo_segment)
        parts.append(self.experiment_id)
        return "__".join(parts) + ".yml"
