"""Shared machinery for the eight coalition-based algorithms (Sim-/Dis- x
SACoaL/SACowaL x kappa/tau).

Factors out the semantic bootstrap (bootstrap training + full-cache
initialization, optionally alongside epsilon warmup refinement for the
epsilon family), the orientation-score transform shared by the Sim/Dis
variants, and the two coalition-construction rules (TopK / threshold), since
these are identical across the epsilon and MH families; the pairwise mixing
mechanics themselves are left to each concrete algorithm module so each stays
directly traceable to its ``algorithms.tex`` section.
"""

from __future__ import annotations

from math import ceil
from typing import Literal

import networkx as nx
import torch
from torch import nn

from royalflushlab.algorithms.base import (
    DEGREE_MESSAGE_BYTES,
    EPSILON_MESSAGE_BYTES,
    ActionResult,
    Message,
)
from royalflushlab.algorithms.compatibility import compatibility_score
from royalflushlab.algorithms.consensus_step import synchronous_epsilon_sweep
from royalflushlab.algorithms.param_ops import flatten_parameters
from royalflushlab.config.schemas.training import TrainingConfig
from royalflushlab.scheduler.topk import top_k
from royalflushlab.training.local_train import train_local

SimilarityBasis = Literal["model", "initial_training"]
"""What the compatibility cache compares.

``model``: the current models, refreshed for a pair at each of its exchanges.
``initial_training``: how each model changed in the semantic bootstrap, measured
once. Agents that start from the same weights and mix often have nearly equal
models, so ``model`` scores end up close to 1 and mostly reflect when a pair last
met; the changes still differ between agents with different data.
"""


def run_semantic_bootstrap(
    *,
    agent_ids: list[str],
    graph: nx.Graph,
    models: dict[str, nn.Module],
    agent_train_data: dict[str, tuple[torch.Tensor, torch.Tensor]],
    training_config: TrainingConfig,
    bootstrap_epochs: int,
    run_seed: int,
    device: torch.device,
    call_index: dict[str, int],
    similarity_function: str,
    similarity_basis: SimilarityBasis,
    model_type: str,
    model_bytes: int,
    epsilons: dict[str, float] | None,
    exchange_degree: bool,
) -> tuple[ActionResult, dict[str, dict[str, float]]]:
    """Bootstrap-train every agent, then initialize the full compatibility cache.

    ``epsilons`` (mutated in place) enables the epsilon-warmup refinement
    that SACoaL-kappa/tau perform alongside cache initialization; pass
    ``None`` for the MH family (SACowaL-kappa/tau), which has no epsilon
    state. ``exchange_degree`` sends the one-time initial degree payload for
    the MH family. Both values of ``similarity_basis`` use the models exchanged
    here and send the same messages.
    """
    start = {agent_id: flatten_parameters(models[agent_id]).clone() for agent_id in agent_ids}
    total_steps = 0
    total_samples = 0
    for agent_id in agent_ids:
        features, labels = agent_train_data[agent_id]
        result = train_local(
            models[agent_id],
            features=features,
            labels=labels,
            training=training_config,
            epochs=bootstrap_epochs,
            run_seed=run_seed,
            owner_id=agent_id,
            call_index=call_index[agent_id],
            device=device,
        )
        call_index[agent_id] += 1
        total_steps += result.optimizer_steps
        total_samples += result.training_samples

    messages: list[Message] = []
    cache: dict[str, dict[str, float]] = {agent_id: {} for agent_id in agent_ids}
    compared = {agent_id: flatten_parameters(models[agent_id]) for agent_id in agent_ids}
    if similarity_basis == "initial_training":
        compared = {agent_id: compared[agent_id] - start[agent_id] for agent_id in agent_ids}
    for agent_id in agent_ids:
        for neighbor in graph.neighbors(agent_id):
            messages.append(
                Message(model_type, agent_id, neighbor, "semantic_bootstrap", model_bytes)
            )
            if epsilons is not None:
                messages.append(
                    Message(
                        "epsilon", agent_id, neighbor, "semantic_bootstrap", EPSILON_MESSAGE_BYTES
                    )
                )
            if exchange_degree:
                messages.append(
                    Message(
                        "degree",
                        agent_id,
                        neighbor,
                        "degree_initial_exchange",
                        DEGREE_MESSAGE_BYTES,
                    )
                )
            cache[agent_id][neighbor] = compatibility_score(
                similarity_function, compared[agent_id], compared[neighbor]
            )

    if epsilons is not None:
        updated = synchronous_epsilon_sweep(dict(epsilons), graph)
        epsilons.clear()
        epsilons.update(updated)

    return (
        ActionResult(
            training_steps=total_steps, training_samples=total_samples, messages=tuple(messages)
        ),
        cache,
    )


Orientation = Literal["sim", "dis"]


def orientation_scores(cache: dict[str, float], eta: Orientation) -> dict[str, float]:
    """The orientation score :math:`q_{i,\\eta}(j)` used by every Sim-/Dis-
    prefixed coalition algorithm: ``sigma_i(j)`` for ``eta="sim"``
    (similarity-prioritizing, largest-compatibility neighbors rank first) or
    ``1 - sigma_i(j)`` for ``eta="dis"`` (dissimilarity-prioritizing,
    least-compatible neighbors rank first). Downstream, :func:`topk_coalition`
    and :func:`threshold_coalition` operate on this transformed score, so a
    Dis-variant's ``tau`` threshold on ``q`` is equivalent to
    ``sigma_i(j) <= 1 - tau`` on the raw cache without any special-casing.
    """
    if eta == "sim":
        return dict(cache)
    return {neighbor: 1.0 - score for neighbor, score in cache.items()}


def topk_coalition(
    neighbors: list[str], scores: dict[str, float], kappa: float
) -> tuple[list[str], list[str]]:
    """Sim-/Dis-SACoaL-kappa / Sim-/Dis-SACowaL-kappa coalition rule.

    ``scores`` must already be the orientation score (see
    :func:`orientation_scores`), not necessarily the raw compatibility cache.
    """
    m = ceil(kappa * len(neighbors))
    intra = top_k(neighbors, scores, m)
    intra_set = set(intra)
    out = [n for n in neighbors if n not in intra_set]
    return intra, out


def threshold_coalition(
    neighbors: list[str], scores: dict[str, float], tau: float
) -> tuple[list[str], list[str]]:
    """Sim-/Dis-SACoaL-tau / Sim-/Dis-SACowaL-tau coalition rule.

    ``scores`` must already be the orientation score (see
    :func:`orientation_scores`), not necessarily the raw compatibility cache.
    """
    intra = sorted(n for n in neighbors if scores[n] >= tau)
    out = sorted(n for n in neighbors if scores[n] < tau)
    return intra, out
