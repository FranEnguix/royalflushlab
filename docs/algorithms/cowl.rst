``cowl`` -- Consensus-weighted Learning
=========================================

The synchronous Metropolis-Hastings (MH) counterpart of :doc:`col`. Same
local-training schedule, but the common ``epsilon`` step is replaced by
locally-computed symmetric edge weights, so there is **no consensus-step
warmup**.

MH edge weights
-------------------

.. math::

   w_{ij} = \frac{1}{1 + \max(d_i, d_j)}, \qquad w_{ii} = 1 - \sum_{j \in N_i} w_{ij}

computed at the first ordinary consensus interaction from each agent's own
degree and its neighbors' degrees (exchanged alongside the model). The
resulting matrix :math:`W` is symmetric and doubly stochastic; each
consensus interaction is :math:`\Theta^{(r,h+1)} = W\,\Theta^{(r,h)}`,
average-preserving for a fixed connected graph.

- **Model ownership**: one model per agent.
- **Communication**: an initial one-time degree exchange
  (``type=degree``, ``topic=degree_initial_exchange``; cached and reused
  thereafter since the topology is static in v1), then a model exchange at
  every consensus interaction (``topic=consensus_exchange``) — no
  ``epsilon`` payload.
- **Applicable budgets**: all four.
- **Topology**: required.

Implementation: ``royalflushlab.algorithms.cowl.CowlAlgorithm``; the pure
MH-weight math lives in ``royalflushlab.algorithms.mh_weights``.
