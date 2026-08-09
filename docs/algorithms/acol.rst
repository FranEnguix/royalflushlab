``acol`` -- Asynchronous Consensus-based Learning
===================================================

The asynchronous, pairwise counterpart of :doc:`col`. Removes the
all-neighbor synchronization requirement: at each discrete event, a
scheduler-selected agent samples one neighbor uniformly at random and the
pair exchanges models and ``epsilon``.

Discrete-event structure
----------------------------

Each call to ``run_next_action()`` performs exactly one atomic step for
one scheduler-selected agent (see :doc:`../determinism` and
:doc:`../budgets`):

1. If the agent's local round has not yet started, it trains
   (``local_epochs``).
2. Otherwise, it performs its next of ``H``
   (``params.consensus_iterations``) pairwise consensus interactions:
   sample a neighbor uniformly at random, exchange
   ``(theta, epsilon)``, update both agents' ``epsilon`` to
   :math:`\min(\epsilon_i, \epsilon_j)`, then apply the symmetric pairwise
   update

   .. math::

      \theta_i^{(t+1)} = (1 - \epsilon^{(t+1)})\,\theta_i^{(t)} + \epsilon^{(t+1)}\,\theta_j^{(t)}

   (and symmetrically for ``j``), which preserves
   :math:`\theta_i^{(t+1)} + \theta_j^{(t+1)} = \theta_i^{(t)} + \theta_j^{(t)}`.

The contacted neighbor is mutated in place as a side effect of the event
and does not consume one of its own scheduler activations.

Consensus-step warmup
--------------------------

Identical initialization to :doc:`col` (``epsilon_i = 1/d_i``), but the
``W_warm`` warmup interactions are pairwise events rather than synchronous
sweeps: the scheduler selects an initiator (among agents that still need
more warmup interactions), which samples a neighbor and both converge to
:math:`\min(\epsilon_i, \epsilon_j)`.

- **Model ownership**: one model per agent.
- **Communication**: per interaction, one model message and one
  ``epsilon`` message in each direction (4 messages total).
- **Applicable budgets**: all four.
- **Topology**: required.

Implementation: ``royalflushlab.algorithms.acol.AcolAlgorithm``.
