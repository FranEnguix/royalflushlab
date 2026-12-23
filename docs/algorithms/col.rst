``col`` -- Consensus-based Learning
=====================================

Synchronous decentralized Consensus-learning. Every learning round starts
with local training, then applies ``H`` (``params.consensus_iterations``)
synchronous all-neighbor consensus interactions using a common,
dynamically-discovered step size ``epsilon``.

Consensus-step warmup
-------------------------

Before the first round, every agent initializes
``epsilon_i = 1 / degree_i`` and runs ``W_warm``
(``params.consensus_step_warmup_iterations``) synchronous all-neighbor
sweeps:

.. math::

   \epsilon_i^{(w+1)} = \min\left(\epsilon_i^{(w)}, \min_{j \in N_i} \epsilon_j^{(w)}\right)

computed **simultaneously** from the previous sweep's values (never
sequentially per agent), converging to ``1 / max_degree`` for a connected
graph within a diameter's worth of sweeps. No model parameters are
exchanged during warmup, only the scalar ``epsilon``. Royal Flush Lab treats
the entire warmup phase as one atomic action (see :doc:`../determinism`).

Consensus update
--------------------

Each of the ``H`` interactions:

.. math::

   \theta_i^{(r,h+1)} = (1 - \epsilon_i d_i)\, \theta_i^{(r,h)} + \epsilon_i \sum_{j \in N_i} \theta_j^{(r,h)}

a convex combination once ``epsilon`` has converged, computed
simultaneously across all agents from the previous interaction's values
(so the update is order-independent and average-preserving:
:math:`\Theta^{(r,h+1)} = P\,\Theta^{(r,h)}` with :math:`P = I - \epsilon L_G` symmetric doubly stochastic).

Networks where it does not converge
--------------------------------------

``1 / max_degree`` is at the stability limit of this update. On a bipartite
network where every agent has the same number of neighbors, such as a ring with
an even number of agents, the models oscillate between two groups and never
agree. ``rfl expand`` warns about these networks. The step size is kept as
defined: ``1 / (max_degree + 1)`` would converge, but on every network where all
agents have the same number of neighbors it is exactly :doc:`cowl`.

- **Synchronization**: an agent waits for its neighbors, not for the whole
  network (see :doc:`../rounds`).
- **Model ownership**: one model per agent.
- **Communication**: at every consensus interaction, every agent sends its
  model and its current ``epsilon`` to every neighbor
  (``topic=consensus_exchange``).
- **Applicable budgets**: all four.
- **Topology**: required.

Implementation: ``royalflushlab.algorithms.col.ColAlgorithm``; the pure
warmup/consensus math lives in ``royalflushlab.algorithms.consensus_step``.
