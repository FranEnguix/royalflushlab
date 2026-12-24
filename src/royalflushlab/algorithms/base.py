"""Shared algorithm interface: message/action records and the Algorithm protocol.

Every algorithm produces a stream of :class:`ActionResult` records, one per
complete atomic action (one synchronous global round for algorithms with a
shared round; one discrete event for asynchronous algorithms). A driver
(Phase 7/8) folds these into the budget controller and the artifact writer;
algorithms themselves stay budget-agnostic and are fully testable in
isolation.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Protocol

from torch import nn

EPSILON_MESSAGE_BYTES = 8
DEGREE_MESSAGE_BYTES = 4

CONTROL_PAYLOAD_TYPES: tuple[str, ...] = ("epsilon", "degree", "fingerprint")
"""Message types that carry no model."""

MESSAGE_TOPICS: tuple[str, ...] = (
    "initial_model_distribution",
    "client_update",
    "server_broadcast",
    "consensus_step_warmup",
    "semantic_bootstrap",
    "fingerprint_exchange",
    "consensus_exchange",
    "degree_initial_exchange",
    "degree_refresh",
)


@dataclass(frozen=True)
class Message:
    """One unidirectional logical payload transmission."""

    type: str
    sender: str
    recipient: str
    topic: str
    num_bytes: int


@dataclass(frozen=True)
class ActionResult:
    """Everything a driver needs to know about one completed atomic action."""

    training_steps: int = 0
    training_samples: int = 0
    messages: tuple[Message, ...] = ()
    completed_global_round: int | None = None
    """Set when this action completes a synchronous global round."""
    completed_local_round_agent: str | None = None
    """Set when this action completes one agent's asynchronous local round."""
    acting_agent_id: str | None = None
    """The agent that performed this atomic step, for asynchronous algorithms.
    Populated on every asynchronous action (training or consensus interaction),
    not only when a local round completes."""
    evaluation_agent_ids: tuple[str, ...] = ()
    """Agents whose models should be (re-)evaluated after this action. For a
    synchronous round this is every agent; for an asynchronous local-round
    completion this is every agent (a coherent whole-system snapshot, per
    the design doc), for a non-round-end async action it is empty unless the
    caller explicitly forces an evaluation (e.g. a budget crossing)."""
    consensus_iteration: int | None = None
    """For a synchronous round: the configured number of consensus sweeps
    completed within it (H). For an asynchronous consensus interaction: the
    acting agent's consensus-interaction count within its current local
    round. ``None`` for training-only actions and warmup."""

    def total_bytes(self) -> int:
        return sum(message.num_bytes for message in self.messages)

    def total_messages(self) -> int:
        return len(self.messages)


class Algorithm(Protocol):
    """Minimal shared interface implemented by every algorithm driver."""

    round_kind: str  # "global" or "local"
    requires_topology: bool

    def initialize(self) -> ActionResult:
        """Perform one-time setup (warmup/bootstrap/initial distribution).

        Returns an :class:`ActionResult` describing the communication and
        training work performed, if any.
        """
        ...

    def run_next_action(self) -> ActionResult:
        """Perform exactly one atomic algorithmic action and return its record."""
        ...

    def agent_models(self) -> dict[str, nn.Module]:
        """Every currently-held model, keyed by owner id (agent id, ``server``,
        or ``centralized``)."""
        ...

    def is_finished(self) -> bool:
        """True once this algorithm has no more natural work to perform.

        This is independent of budget success; a driver stops earlier if
        the budget controller reports success first.
        """
        ...


def model_type_messages(
    *,
    model_type: str,
    model_bytes: int,
    sender: str,
    recipients: Iterable[str],
    topic: str,
) -> tuple[Message, ...]:
    """Build one message per recipient for a model-payload broadcast/exchange."""
    return tuple(
        Message(
            type=model_type, sender=sender, recipient=recipient, topic=topic, num_bytes=model_bytes
        )
        for recipient in recipients
    )


@dataclass
class AgentState:
    """Mutable per-agent state shared across the epsilon and MH algorithm families."""

    model: nn.Module
    degree: int
    epsilon: float | None = None
    compatibility: dict[str, float] = field(default_factory=dict)
