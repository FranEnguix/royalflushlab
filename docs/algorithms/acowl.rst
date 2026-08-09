``acowl`` -- Asynchronous Consensus-weighted Learning
========================================================

The asynchronous, pairwise MH counterpart of :doc:`acol` (and the
asynchronous counterpart of :doc:`cowl`): no ``epsilon`` state, no
consensus-step warmup.

- **Discrete-event structure**: identical to :doc:`acol` (train, then
  ``H`` pairwise interactions), except the pairwise update uses the MH
  weight

  .. math::

     w_{ij}^{(t)} = \frac{1}{1 + \max(d_i^{(t)}, d_j^{(t)})}

  computed from degrees exchanged once at initialization
  (``topic=degree_initial_exchange``) and cached thereafter.
- **Model ownership**: one model per agent.
- **Communication**: per interaction, one model message in each direction
  (2 messages total) — no ``epsilon``/``degree`` payload after the initial
  degree exchange.
- **Applicable budgets**: all four.
- **Topology**: required.

Implementation: ``royalflushlab.algorithms.acowl.AcowlAlgorithm``.
