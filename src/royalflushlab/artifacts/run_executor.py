"""Executes one (experiment, seed) run: the core budget-driven execution engine.

Ties together dataset loading/partitioning, topology resolution, an
algorithm driver (Phase 6), the budget controller (Phase 3), and every
artifact writer in this package. Artifacts accumulate in memory and are
flushed to ``run_dir`` from a ``finally`` block, so partial artifacts
survive an exception or ``KeyboardInterrupt`` (design_decisions.md, new
item 15) even though this run-executor does not attempt to survive a hard
process kill.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from time import monotonic
from typing import Any

import psutil
import torch

from royalflushlab.algorithms.base import ActionResult
from royalflushlab.algorithms.factory import ALGORITHM_CLASSES
from royalflushlab.algorithms.swans import SwansAlgorithm
from royalflushlab.artifacts import agent_metrics as agent_metrics_artifacts
from royalflushlab.artifacts import coalitions as coalitions_artifacts
from royalflushlab.artifacts import communication as communication_artifacts
from royalflushlab.artifacts import computer_metrics as computer_metrics_artifacts
from royalflushlab.artifacts import confusion_matrices as confusion_matrices_artifacts
from royalflushlab.artifacts import data_partition as data_partition_artifacts
from royalflushlab.artifacts import global_metrics as global_metrics_artifacts
from royalflushlab.artifacts import model_distance as model_distance_artifacts
from royalflushlab.artifacts import neighbors as neighbors_artifacts
from royalflushlab.artifacts import own_accuracy as own_accuracy_artifacts
from royalflushlab.artifacts import resource_metrics as resource_metrics_artifacts
from royalflushlab.artifacts import run_summary as run_summary_artifacts
from royalflushlab.artifacts import timings as timings_artifacts
from royalflushlab.artifacts.checkpoints import CheckpointManager
from royalflushlab.budgets.clock import PausableClock, WallClock
from royalflushlab.budgets.controller import BudgetController
from royalflushlab.config.schemas.experiment import ConcreteExperiment
from royalflushlab.data.base import ClassInfo
from royalflushlab.data.loader import DEFAULT_DATA_ROOT, load_dataset_bundle
from royalflushlab.data.partition import AgentSplit, partition_agents
from royalflushlab.evaluation.cadence import RoundCadence
from royalflushlab.evaluation.evaluator import evaluate_model
from royalflushlab.evaluation.metrics import POOLED_VALIDATION_SPLIT
from royalflushlab.registries.algorithms import aggregation_kind_for_algorithm, get_algorithm_info
from royalflushlab.topology.naming import internal_id
from royalflushlab.topology.resolve import resolve_topology_graph
from royalflushlab.training import timing as training_timing
from royalflushlab.training.device import resolve_device, synchronized_time
from royalflushlab.training.optim import build_loss
from royalflushlab.training.warmup import warm_up

EPSILON_FAMILY = {
    "col",
    "acol",
    "sim_sacoal_kappa",
    "dis_sacoal_kappa",
    "sim_sacoal_tau",
    "dis_sacoal_tau",
}
MH_FAMILY = {
    "cowl",
    "acowl",
    "swans",
    "sim_sacowal_kappa",
    "dis_sacowal_kappa",
    "sim_sacowal_tau",
    "dis_sacowal_tau",
}
COALITION_FAMILY = {
    "sim_sacoal_kappa",
    "dis_sacoal_kappa",
    "sim_sacoal_tau",
    "dis_sacoal_tau",
    "sim_sacowal_kappa",
    "dis_sacowal_kappa",
    "sim_sacowal_tau",
    "dis_sacowal_tau",
}


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _build_algorithm(
    *,
    experiment: ConcreteExperiment,
    agent_ids: list[str],
    graph: Any,
    agent_train_data: dict[str, tuple[torch.Tensor, torch.Tensor]],
    pooled_train_data: tuple[torch.Tensor, torch.Tensor] | None,
    model_type: str,
    input_shape: tuple[int, ...],
    num_classes: int,
    run_seed: int,
    device: torch.device,
) -> Any:
    algo_name = experiment.algorithm.name
    cls = ALGORITHM_CLASSES[algo_name]
    params = dict(experiment.algorithm.params)
    common: dict[str, Any] = {
        "model_config": experiment.workload.model,
        "training_config": experiment.algorithm_training,
        "input_shape": input_shape,
        "num_classes": num_classes,
        "run_seed": run_seed,
        "device": device,
    }
    if algo_name == "local":
        return cls(agent_ids=agent_ids, agent_train_data=agent_train_data, **common)
    if algo_name == "centralized":
        assert pooled_train_data is not None
        return cls(pooled_train_data=pooled_train_data, **common)
    if algo_name == "fedavg":
        return cls(
            agent_ids=agent_ids, agent_train_data=agent_train_data, model_type=model_type, **common
        )
    if algo_name == "fedprox":
        return cls(
            agent_ids=agent_ids,
            agent_train_data=agent_train_data,
            model_type=model_type,
            mu=params["mu"],
            **common,
        )
    if algo_name in ("col", "acol"):
        return cls(
            agent_ids=agent_ids,
            graph=graph,
            agent_train_data=agent_train_data,
            model_type=model_type,
            consensus_iterations=params["consensus_iterations"],
            consensus_step_warmup_iterations=params["consensus_step_warmup_iterations"],
            **common,
        )
    if algo_name == "swans":
        return cls(
            agent_ids=agent_ids,
            graph=graph,
            agent_train_data=agent_train_data,
            model_type=model_type,
            **params,
            **common,
        )
    if algo_name in ("cowl", "acowl"):
        return cls(
            agent_ids=agent_ids,
            graph=graph,
            agent_train_data=agent_train_data,
            model_type=model_type,
            consensus_iterations=params["consensus_iterations"],
            **common,
        )
    if algo_name in COALITION_FAMILY:
        kwargs: dict[str, Any] = {
            "agent_ids": agent_ids,
            "graph": graph,
            "agent_train_data": agent_train_data,
            "model_type": model_type,
            "consensus_iterations": params["consensus_iterations"],
            "bootstrap_epochs": params["bootstrap_epochs"],
            "similarity_function": params["similarity_function"],
            "similarity_basis": params.get("similarity_basis", "model"),
            "intra_coalition_probability": params["intra_coalition_probability"],
            "eta": "sim" if algo_name.startswith("sim_") else "dis",
            **common,
        }
        if algo_name in EPSILON_FAMILY:
            kwargs["consensus_step_warmup_iterations"] = params["consensus_step_warmup_iterations"]
        if algo_name.endswith("kappa"):
            kwargs["kappa"] = params["kappa"]
        else:
            kwargs["tau"] = params["tau"]
        return cls(**kwargs)
    raise ValueError(f"Unhandled algorithm '{algo_name}'.")  # pragma: no cover - registry-guarded


def _model_scope(owner_id: str) -> str:
    if owner_id == "centralized":
        return "centralized"
    if owner_id == "server":
        return "server"
    return "agent"


def execute_run(
    experiment: ConcreteExperiment,
    *,
    seed: int,
    run_dir: Path,
    graphs_dir: Path,
    data_root: Path = DEFAULT_DATA_ROOT,
    enable_carbon_tracking: bool = True,
) -> tuple[ClassInfo, ...]:
    """Run one (experiment, seed); returns the dataset's canonical class list
    so callers can write the experiment-level ``classes.csv`` without a
    second dataset load."""
    run_id = f"run_seed{seed}"
    wall_clock = WallClock()
    started_at = _now()
    process = psutil.Process()
    process.cpu_percent(interval=None)

    device = resolve_device(experiment.runtime.device)
    algo_info = get_algorithm_info(experiment.algorithm.name)
    model_type = experiment.workload.model.name

    dataset_bundle = load_dataset_bundle(
        experiment.workload.dataset, run_seed=seed, data_root=data_root
    )
    class_ids = [c.class_id for c in dataset_bundle.classes]
    input_shape = dataset_bundle.input_shape
    num_classes = len(class_ids)
    labels_np = dataset_bundle.train_labels.numpy()

    agent_ids = [internal_id(i + 1) for i in range(experiment.num_agents)]

    agent_splits: list[AgentSplit] = []
    agent_train_data: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    agent_val_data: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    pooled_train_data: tuple[torch.Tensor, torch.Tensor] | None = None
    centralized_val_data: tuple[torch.Tensor, torch.Tensor] | None = None

    if experiment.algorithm.name == "centralized":
        pool_splits = partition_agents(
            labels_np,
            num_agents=1,
            distribution=experiment.data_distribution,
            run_seed=seed,
            agent_ids=["centralized"],
        )
        pool_split = pool_splits[0]
        pooled_train_data = (
            dataset_bundle.train_features[pool_split.train_indices],
            dataset_bundle.train_labels[pool_split.train_indices],
        )
        centralized_val_data = (
            dataset_bundle.train_features[pool_split.validation_indices],
            dataset_bundle.train_labels[pool_split.validation_indices],
        )
        agent_splits = [pool_split]
    else:
        agent_splits = partition_agents(
            labels_np,
            num_agents=experiment.num_agents,
            distribution=experiment.data_distribution,
            run_seed=seed,
            agent_ids=agent_ids,
        )
        for split in agent_splits:
            agent_train_data[split.agent_id] = (
                dataset_bundle.train_features[split.train_indices],
                dataset_bundle.train_labels[split.train_indices],
            )
            agent_val_data[split.agent_id] = (
                dataset_bundle.train_features[split.validation_indices],
                dataset_bundle.train_labels[split.validation_indices],
            )

    # Every agent's validation partition together: the server's validation set,
    # and the common set that agent-owned models are also scored on.
    pooled_val_data: tuple[torch.Tensor, torch.Tensor] | None = None
    if agent_val_data:
        pooled_val_data = (
            torch.cat([agent_val_data[a][0] for a in agent_ids]),
            torch.cat([agent_val_data[a][1] for a in agent_ids]),
        )

    graph = None
    if experiment.topology is not None:
        graph = resolve_topology_graph(
            experiment.topology,
            num_agents=experiment.num_agents,
            run_seed=seed,
            graphs_dir=graphs_dir,
        )

    # Everything above and in this block happens before measuring starts: the
    # warmup, then the energy tracker (whose startup is slow), then the memory
    # level that the algorithm's own models and state are compared against.
    warm_up(experiment, dataset_bundle, run_seed=seed, device=device)
    run_dir.mkdir(parents=True, exist_ok=True)
    carbon_handle = computer_metrics_artifacts.start_carbon_tracking(
        output_dir=run_dir, enabled=enable_carbon_tracking
    )
    start_resource_row = {
        "run_id": run_id,
        "record_type": "run_start",
        "activity_scope": "instrumentation",
        "sampled_at_utc": _now(),
        "algorithm_elapsed_seconds": 0.0,
        "wall_time_seconds": wall_clock.elapsed(),
        **resource_metrics_artifacts.sample_resources(process, device=device),
    }

    algorithm = _build_algorithm(
        experiment=experiment,
        agent_ids=agent_ids,
        graph=graph,
        agent_train_data=agent_train_data,
        pooled_train_data=pooled_train_data,
        model_type=model_type,
        input_shape=input_shape,
        num_classes=num_classes,
        run_seed=seed,
        device=device,
    )

    common_dir = run_dir / "common"
    communication_dir = run_dir / "communication"
    checkpoints_dir = run_dir / "checkpoints"
    coalition_dir = run_dir / "coalition"

    checkpoint_manager = CheckpointManager(checkpoints_dir, run_id)
    loss_fn = build_loss(experiment.training)

    timings_rows: list[dict[str, Any]] = []
    resource_rows: list[dict[str, Any]] = [start_resource_row]
    agent_metric_rows: list[dict[str, Any]] = []
    global_metric_rows: list[dict[str, Any]] = []
    confusion_rows: list[dict[str, Any]] = []
    model_distance_rows: list[dict[str, Any]] = []
    own_accuracy_rows: list[dict[str, Any]] = []
    shares_by_agent = own_accuracy_artifacts.label_shares(agent_splits, labels_np, class_ids)
    message_rows: list[dict[str, Any]] = []
    coalition_rows: list[dict[str, Any]] = []

    state = {"message_index": 0, "checkpoint_counter": 0}

    def next_checkpoint_id() -> str:
        state["checkpoint_counter"] += 1
        return f"e{state['checkpoint_counter']:06d}"

    algo_clock = PausableClock(time_fn=lambda: synchronized_time(device, monotonic))
    algorithm_energy = carbon_handle.algorithm_energy

    def pause_algorithm() -> None:
        # The clock first: it waits for the device, so the energy reading
        # covers all of the algorithm's work and its own cost is not timed.
        algo_clock.pause()
        algorithm_energy.pause()

    def resume_algorithm() -> None:
        algorithm_energy.resume()
        algo_clock.resume()

    training_timing.reset()

    def eval_data_for(
        owner_id: str, split: str
    ) -> tuple[torch.Tensor, torch.Tensor, str, str | None]:
        if split == "test":
            return dataset_bundle.test_features, dataset_bundle.test_labels, "global", None
        if owner_id in agent_val_data:
            features, labels = agent_val_data[owner_id]
            return features, labels, "agent", owner_id
        if owner_id == "centralized":
            assert centralized_val_data is not None
            return centralized_val_data[0], centralized_val_data[1], "global", None
        if owner_id == "server":
            assert pooled_val_data is not None
            return pooled_val_data[0], pooled_val_data[1], "global", None
        raise ValueError(f"No validation data for owner '{owner_id}'.")  # pragma: no cover

    def sample_resource_row(
        *,
        record_type: str,
        checkpoint_id: str | None,
        activity_scope: str,
        consensus_iteration: int | None = None,
    ) -> None:
        sample = resource_metrics_artifacts.sample_resources(process, device=device)
        resource_rows.append(
            {
                "run_id": run_id,
                "record_type": record_type,
                "checkpoint_id": checkpoint_id,
                "activity_scope": activity_scope,
                "agent_id": None,
                "global_round": None,
                "local_round": None,
                "consensus_iteration": consensus_iteration,
                "sampled_at_utc": _now(),
                "algorithm_elapsed_seconds": algo_clock.elapsed(),
                "wall_time_seconds": wall_clock.elapsed(),
                **sample,
            }
        )

    def do_evaluation(
        *,
        owner_ids: list[str],
        reason: str,
        global_round: int | None,
        local_round: int | None,
        consensus_iteration: int | None,
        checkpoint_worthy: bool,
        models: dict[str, Any],
    ) -> str:
        checkpoint_id = next_checkpoint_id()
        evaluated_at = _now()
        pause_algorithm()

        per_agent_val_metrics: dict[str, dict[str, float]] = {}
        per_agent_val_samples: dict[str, int] = {}
        per_agent_pooled_val_metrics: dict[str, dict[str, float]] = {}
        per_agent_pooled_val_samples: dict[str, int] = {}
        per_agent_test_metrics: dict[str, dict[str, float]] = {}
        per_agent_test_samples: dict[str, int] = {}

        for owner_id in owner_ids:
            model = models[owner_id]

            v_features, v_labels, v_scope, v_agent = eval_data_for(owner_id, "validation")
            v_result = evaluate_model(
                model,
                features=v_features,
                labels=v_labels,
                class_ids=class_ids,
                loss_fn=loss_fn,
                device=device,
            )
            agent_metric_rows.extend(
                agent_metrics_artifacts.build_agent_metric_rows(
                    run_id=run_id,
                    checkpoint_id=checkpoint_id,
                    evaluated_at_utc=evaluated_at,
                    global_round=global_round,
                    local_round=local_round,
                    consensus_iteration=consensus_iteration,
                    owner_id=owner_id,
                    split="validation",
                    metrics=v_result.metrics,
                    num_samples=v_result.num_samples,
                    evaluation_scope=v_scope,
                    evaluation_agent_id=v_agent,
                )
            )
            per_agent_val_metrics[owner_id] = v_result.metrics
            per_agent_val_samples[owner_id] = v_result.num_samples

            if owner_id in agent_val_data:
                assert pooled_val_data is not None
                p_result = evaluate_model(
                    model,
                    features=pooled_val_data[0],
                    labels=pooled_val_data[1],
                    class_ids=class_ids,
                    loss_fn=loss_fn,
                    device=device,
                )
                agent_metric_rows.extend(
                    agent_metrics_artifacts.build_agent_metric_rows(
                        run_id=run_id,
                        checkpoint_id=checkpoint_id,
                        evaluated_at_utc=evaluated_at,
                        global_round=global_round,
                        local_round=local_round,
                        consensus_iteration=consensus_iteration,
                        owner_id=owner_id,
                        split=POOLED_VALIDATION_SPLIT,
                        metrics=p_result.metrics,
                        num_samples=p_result.num_samples,
                        evaluation_scope="global",
                        evaluation_agent_id=None,
                    )
                )
                per_agent_pooled_val_metrics[owner_id] = p_result.metrics
                per_agent_pooled_val_samples[owner_id] = p_result.num_samples

            t_result = evaluate_model(
                model,
                features=dataset_bundle.test_features,
                labels=dataset_bundle.test_labels,
                class_ids=class_ids,
                loss_fn=loss_fn,
                device=device,
            )
            agent_metric_rows.extend(
                agent_metrics_artifacts.build_agent_metric_rows(
                    run_id=run_id,
                    checkpoint_id=checkpoint_id,
                    evaluated_at_utc=evaluated_at,
                    global_round=global_round,
                    local_round=local_round,
                    consensus_iteration=consensus_iteration,
                    owner_id=owner_id,
                    split="test",
                    metrics=t_result.metrics,
                    num_samples=t_result.num_samples,
                    evaluation_scope="global",
                    evaluation_agent_id=None,
                )
            )
            per_agent_test_metrics[owner_id] = t_result.metrics
            per_agent_test_samples[owner_id] = t_result.num_samples
            own_accuracy_rows.extend(
                own_accuracy_artifacts.build_own_accuracy_rows(
                    run_id=run_id,
                    checkpoint_id=checkpoint_id,
                    model_owner_id=owner_id,
                    confusion_matrix=t_result.confusion_matrix,
                    shares_by_agent=shares_by_agent,
                )
            )

            checkpoint_manager.consider_best(
                owner_id=owner_id,
                checkpoint_id=checkpoint_id,
                model=model,
                validation_f1_macro=v_result.metrics["f1_macro"],
                global_round=global_round,
                local_round=local_round,
                consensus_iteration=consensus_iteration,
            )

            if checkpoint_worthy:
                confusion_rows.append(
                    confusion_matrices_artifacts.build_confusion_matrix_row(
                        run_id=run_id,
                        checkpoint_id=checkpoint_id,
                        global_round=global_round,
                        local_round=local_round,
                        consensus_iteration=consensus_iteration,
                        model_scope=_model_scope(owner_id),
                        model_owner_id=owner_id,
                        class_ids=class_ids,
                        matrix=t_result.confusion_matrix,
                    )
                )

        if len(owner_ids) > 1:
            model_distance_rows.append(
                {
                    "run_id": run_id,
                    "checkpoint_id": checkpoint_id,
                    "num_models": len(owner_ids),
                    "relative_distance": model_distance_artifacts.relative_model_distance(
                        [models[owner_id] for owner_id in owner_ids]
                    ),
                }
            )

        aggregation = aggregation_kind_for_algorithm(experiment.algorithm.name)
        if aggregation in ("centralized_model", "server_model"):
            owner_id = owner_ids[0]
            global_metric_rows.extend(
                global_metrics_artifacts.build_single_model_global_rows(
                    run_id=run_id,
                    checkpoint_id=checkpoint_id,
                    evaluated_at_utc=evaluated_at,
                    global_round=global_round,
                    split="validation",
                    aggregation=aggregation,
                    metrics=per_agent_val_metrics[owner_id],
                    num_samples=per_agent_val_samples[owner_id],
                )
            )
            global_metric_rows.extend(
                global_metrics_artifacts.build_single_model_global_rows(
                    run_id=run_id,
                    checkpoint_id=checkpoint_id,
                    evaluated_at_utc=evaluated_at,
                    global_round=global_round,
                    split="test",
                    aggregation=aggregation,
                    metrics=per_agent_test_metrics[owner_id],
                    num_samples=per_agent_test_samples[owner_id],
                )
            )
        else:
            global_metric_rows.extend(
                global_metrics_artifacts.build_agent_aggregate_global_rows(
                    run_id=run_id,
                    checkpoint_id=checkpoint_id,
                    evaluated_at_utc=evaluated_at,
                    global_round=global_round,
                    split="validation",
                    per_agent_metrics=per_agent_val_metrics,
                    per_agent_num_samples=per_agent_val_samples,
                )
            )
            global_metric_rows.extend(
                global_metrics_artifacts.build_agent_aggregate_global_rows(
                    run_id=run_id,
                    checkpoint_id=checkpoint_id,
                    evaluated_at_utc=evaluated_at,
                    global_round=global_round,
                    split=POOLED_VALIDATION_SPLIT,
                    per_agent_metrics=per_agent_pooled_val_metrics,
                    per_agent_num_samples=per_agent_pooled_val_samples,
                )
            )
            global_metric_rows.extend(
                global_metrics_artifacts.build_agent_aggregate_global_rows(
                    run_id=run_id,
                    checkpoint_id=checkpoint_id,
                    evaluated_at_utc=evaluated_at,
                    global_round=global_round,
                    split="test",
                    per_agent_metrics=per_agent_test_metrics,
                    per_agent_num_samples=per_agent_test_samples,
                )
            )

        timings_rows.append(
            {
                "run_id": run_id,
                "record_type": "evaluation",
                "checkpoint_id": checkpoint_id,
                "evaluation_reason": reason,
                "agent_id": None,
                "global_round": global_round,
                "local_round": local_round,
                "consensus_iteration": consensus_iteration,
                "started_at_utc": evaluated_at,
                # Equal to evaluated_at_utc in agent_metrics.csv/global_metrics.csv for this
                # checkpoint_id, per output invariant 20.
                "finished_at_utc": evaluated_at,
                "algorithm_elapsed_seconds": algo_clock.elapsed(),
                "wall_time_seconds": wall_clock.elapsed(),
                "duration_seconds": 0.0,
                "cumulative_message_count": budget_controller.counters.message_count,
                "cumulative_communication_bytes": budget_controller.counters.communication_bytes,
                "cumulative_optimizer_steps": cumulative_optimizer_steps["value"],
                "cumulative_training_samples": budget_controller.counters.training_examples,
                "algorithm_energy_joules": algorithm_energy.joules,
            }
        )
        sample_resource_row(
            record_type="evaluation",
            checkpoint_id=checkpoint_id,
            activity_scope="instrumentation",
            consensus_iteration=consensus_iteration,
        )
        resume_algorithm()
        return checkpoint_id

    algo_info_applicable = algo_info.applicable_budgets
    training_pool_size = sum(len(split.train_indices) for split in agent_splits)
    cadence = RoundCadence(examples_per_round=training_pool_size * experiment.training.local_epochs)
    budget_controller = BudgetController(
        targets=experiment.budgets.resolve(training_pool_size=training_pool_size),
        applicable_budgets=algo_info_applicable,
        required_budgets=algo_info.required_budgets,
        clock=algo_clock,
    )

    # Independent of the training_examples budget counter below: this tracks
    # actual optimizer.step() calls purely as a diagnostic (one "step" means
    # one minibatch update, which is ambiguous once batch_size differs across
    # experiments, so it is never used as a comparison budget).
    cumulative_optimizer_steps = {"value": 0}
    previous_coalitions: dict[str, tuple[list[str], list[str]]] = {}

    def record_coalitions_if_present(
        agent_id: str, local_round: int, consensus_iteration: int | None
    ) -> None:
        coalitions_map = getattr(algorithm, "_coalitions", None)
        if coalitions_map is None or agent_id not in coalitions_map:
            return
        intra, out = coalitions_map[agent_id]
        previous = previous_coalitions.get(agent_id)
        change_type = coalitions_artifacts.coalition_change_type(
            previous=previous, intra=intra, out=out
        )
        if change_type is None:
            return
        selection_rule = "top_k" if hasattr(algorithm, "kappa") else "threshold"
        selection_parameter = getattr(algorithm, "kappa", None)
        if selection_parameter is None:
            selection_parameter = getattr(algorithm, "tau", None)
        coalition_rows.append(
            coalitions_artifacts.build_coalition_row(
                run_id=run_id,
                agent_id=agent_id,
                local_round=local_round,
                consensus_iteration=consensus_iteration,
                updated_at_utc=_now(),
                algorithm_elapsed_seconds=algo_clock.elapsed(),
                wall_time_seconds=wall_clock.elapsed(),
                change_type=change_type,
                selection_rule=selection_rule,
                selection_parameter=selection_parameter,
                intra=intra,
                out=out,
            )
        )
        previous_coalitions[agent_id] = (list(intra), list(out))

    def process_action(result: ActionResult) -> None:
        cumulative_optimizer_steps["value"] += result.training_steps
        budget_controller.record_training_examples(result.training_samples)
        total_bytes = result.total_bytes()
        total_messages = result.total_messages()
        if total_messages:
            budget_controller.record_communication(
                num_bytes=total_bytes, num_messages=total_messages
            )

        consensus_iteration = result.consensus_iteration
        if result.completed_global_round is not None:
            record_type = "global_round"
            global_round: int | None = result.completed_global_round
            local_round: int | None = None
        elif result.completed_local_round_agent is not None:
            record_type = "local_round"
            global_round = None
            round_tracker = getattr(algorithm, "round_tracker", None)
            local_round = (
                round_tracker.local_round(result.completed_local_round_agent)
                if round_tracker is not None
                else None
            )
            record_coalitions_if_present(
                result.completed_local_round_agent, local_round or 0, consensus_iteration
            )
        else:
            record_type = "consensus_iteration"
            global_round = None
            local_round = None
            if result.acting_agent_id is not None:
                round_tracker = getattr(algorithm, "round_tracker", None)
                local_round = (
                    round_tracker.local_round(result.acting_agent_id)
                    if round_tracker is not None
                    else None
                )
                record_coalitions_if_present(
                    result.acting_agent_id, local_round or 0, consensus_iteration
                )

        for message in result.messages:
            state["message_index"] += 1
            message_rows.append(
                communication_artifacts.build_message_row(
                    run_id=run_id,
                    message_index=state["message_index"],
                    message=message,
                    global_round=global_round,
                    local_round=local_round,
                    consensus_iteration=consensus_iteration,
                    sent_timestamp=_now(),
                )
            )

        newly_crossed = budget_controller.complete_action()

        timings_rows.append(
            {
                "run_id": run_id,
                "record_type": record_type,
                "checkpoint_id": None,
                "evaluation_reason": None,
                "agent_id": result.completed_local_round_agent or result.acting_agent_id,
                "global_round": global_round,
                "local_round": local_round,
                "consensus_iteration": consensus_iteration,
                "started_at_utc": _now(),
                "finished_at_utc": _now(),
                "algorithm_elapsed_seconds": algo_clock.elapsed(),
                "wall_time_seconds": wall_clock.elapsed(),
                "duration_seconds": 0.0,
                "cumulative_message_count": budget_controller.counters.message_count,
                "cumulative_communication_bytes": budget_controller.counters.communication_bytes,
                "cumulative_optimizer_steps": cumulative_optimizer_steps["value"],
                "cumulative_training_samples": budget_controller.counters.training_examples,
            }
        )
        # Sampling is instrumentation: a GPU driver query must not consume the
        # algorithm_time_seconds budget.
        with algo_clock.paused():
            sample_resource_row(
                record_type=record_type,
                checkpoint_id=None,
                activity_scope="algorithm",
                consensus_iteration=consensus_iteration,
            )

        models = dict(algorithm.agent_models())
        # A global round is always evaluated. Agents of an asynchronous algorithm
        # finish theirs one by one, so only one in num_agents of those is.
        round_is_due = bool(result.evaluation_agent_ids) and (
            result.completed_global_round is not None
            or cadence.is_due(budget_controller.counters.training_examples)
        )
        if round_is_due or (result.evaluation_agent_ids and newly_crossed):
            reason = "round_end_and_budget" if newly_crossed else "round_end"
            checkpoint_id = do_evaluation(
                owner_ids=list(result.evaluation_agent_ids),
                reason=reason,
                global_round=global_round,
                local_round=local_round,
                consensus_iteration=consensus_iteration,
                checkpoint_worthy=bool(newly_crossed),
                models=models,
            )
        elif newly_crossed:
            checkpoint_id = do_evaluation(
                owner_ids=list(models),
                reason="budget",
                global_round=global_round,
                local_round=local_round,
                consensus_iteration=consensus_iteration,
                checkpoint_worthy=True,
                models=models,
            )
        else:
            checkpoint_id = None

        if newly_crossed and checkpoint_id is not None:
            pause_algorithm()
            for owner_id, model in models.items():
                for kind in newly_crossed:
                    checkpoint_manager.record_budget_checkpoint(
                        owner_id=owner_id,
                        budget_name=kind,
                        checkpoint_id=checkpoint_id,
                        model=model,
                        target=float(getattr(budget_controller.targets, kind)),
                        actual=budget_controller.counters.value(kind),
                        global_round=global_round,
                        local_round=local_round,
                        consensus_iteration=consensus_iteration,
                    )
            resume_algorithm()

    algorithm_energy.resume()
    algo_clock.start()
    try:
        initial_models = dict(algorithm.agent_models())
        do_evaluation(
            owner_ids=list(initial_models),
            reason="initial",
            global_round=None,
            local_round=None,
            consensus_iteration=None,
            checkpoint_worthy=False,
            models=initial_models,
        )

        process_action(algorithm.initialize())
        while not budget_controller.all_required_crossed():
            process_action(algorithm.run_next_action())

        final_models = dict(algorithm.agent_models())
        final_checkpoint_id = do_evaluation(
            owner_ids=list(final_models),
            reason="final",
            global_round=None,
            local_round=None,
            consensus_iteration=None,
            checkpoint_worthy=True,
            models=final_models,
        )
        pause_algorithm()  # for good: only artifacts are left to write
        for owner_id, model in final_models.items():
            checkpoint_manager.record_last(
                owner_id=owner_id,
                checkpoint_id=final_checkpoint_id,
                model=model,
                global_round=None,
                local_round=None,
                consensus_iteration=None,
            )
        checkpoint_manager.finalize_best()
        finished_at = _now()

        timings_rows.insert(
            0,
            {
                "run_id": run_id,
                "record_type": "run_start",
                "checkpoint_id": None,
                "evaluation_reason": None,
                "agent_id": None,
                "global_round": None,
                "local_round": None,
                "consensus_iteration": None,
                "started_at_utc": started_at,
                "finished_at_utc": started_at,
                "algorithm_elapsed_seconds": 0.0,
                "wall_time_seconds": 0.0,
                "duration_seconds": 0.0,
                "cumulative_message_count": 0,
                "cumulative_communication_bytes": 0,
                "cumulative_optimizer_steps": 0,
                "cumulative_training_samples": 0,
            },
        )
        timings_rows.append(
            {
                "run_id": run_id,
                "record_type": "run_end",
                "checkpoint_id": None,
                "evaluation_reason": None,
                "agent_id": None,
                "global_round": None,
                "local_round": None,
                "consensus_iteration": None,
                "started_at_utc": finished_at,
                "finished_at_utc": finished_at,
                "algorithm_elapsed_seconds": algo_clock.elapsed(),
                "wall_time_seconds": wall_clock.elapsed(),
                "duration_seconds": 0.0,
                "cumulative_message_count": budget_controller.counters.message_count,
                "cumulative_communication_bytes": budget_controller.counters.communication_bytes,
                "cumulative_optimizer_steps": cumulative_optimizer_steps["value"],
                "cumulative_training_samples": budget_controller.counters.training_examples,
            }
        )

        run_summary_artifacts.write_run_summary_csv(
            common_dir / "run_summary.csv",
            {
                "run_id": run_id,
                "seed": seed,
                "started_at_utc": started_at,
                "finished_at_utc": finished_at,
                "wall_time_seconds": wall_clock.elapsed(),
                "algorithm_time_seconds": algo_clock.elapsed(),
                "instrumentation_time_seconds": wall_clock.elapsed() - algo_clock.elapsed(),
                "training_time_seconds": training_timing.total(),
                "device": device.type,
            },
        )
    finally:
        carbon_result = computer_metrics_artifacts.stop_carbon_tracking(
            carbon_handle,
            carbon_intensity_g_per_kwh=experiment.runtime.carbon_intensity_g_per_kwh,
        )
        computer_metrics_artifacts.write_computer_metrics_csv(
            common_dir / "computer_metrics.csv", run_id, carbon_result
        )
        data_partition_artifacts.write_data_partition_csv(
            common_dir / "data_partition.csv",
            data_partition_artifacts.build_data_partition_rows(
                run_id=run_id,
                seed=seed,
                agent_splits=agent_splits,
                train_labels=labels_np,
                test_labels=dataset_bundle.test_labels.numpy(),
                class_ids=class_ids,
            ),
        )
        timings_artifacts.write_timings_csv(common_dir / "timings.csv", timings_rows)
        resource_metrics_artifacts.write_resource_metrics_csv(
            common_dir / "resource_metrics.csv", resource_rows
        )
        agent_metrics_artifacts.write_agent_metrics_csv(
            common_dir / "agent_metrics.csv", agent_metric_rows
        )
        global_metrics_artifacts.write_global_metrics_csv(
            common_dir / "global_metrics.csv", global_metric_rows
        )
        confusion_matrices_artifacts.write_confusion_matrices_csv(
            common_dir / "confusion_matrices.csv", confusion_rows
        )
        own_accuracy_artifacts.write_own_accuracy_csv(
            common_dir / "own_accuracy.csv", own_accuracy_rows
        )
        if model_distance_rows:
            model_distance_artifacts.write_model_distance_csv(
                common_dir / "model_distance.csv", model_distance_rows
            )
        if graph is not None:
            neighbors_artifacts.write_neighbors_csv(
                common_dir / "neighbors.csv",
                neighbors_artifacts.build_initial_neighbor_rows(
                    run_id=run_id, graph=graph, timestamp=started_at
                ),
            )
        if experiment.algorithm.name in COALITION_FAMILY:
            coalitions_artifacts.write_coalitions_csv(
                coalition_dir / "coalitions.csv", coalition_rows
            )

        model_sizes: dict[str, int] = {}
        models_now = dict(algorithm.agent_models())
        if models_now:
            from royalflushlab.models.sizing import model_size_bytes

            model_sizes[model_type] = model_size_bytes(next(iter(models_now.values())))
        if experiment.algorithm.name in EPSILON_FAMILY:
            model_sizes["epsilon"] = 8
        if isinstance(algorithm, SwansAlgorithm):
            model_sizes["fingerprint"] = algorithm.fingerprint_bytes
        if experiment.algorithm.name in MH_FAMILY:
            model_sizes["degree"] = 4
        communication_artifacts.write_model_sizes_csv(
            communication_dir / "model_sizes.csv", model_sizes
        )
        communication_artifacts.write_messages_csv(communication_dir / "messages.csv", message_rows)

        checkpoint_manager.write_manifest(checkpoints_dir / "checkpoint_manifest.csv")

    return dataset_bundle.classes
