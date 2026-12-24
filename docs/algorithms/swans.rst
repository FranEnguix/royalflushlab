``swans`` -- Semantic-Weighted Automatic Neighbor Selection
==============================================================

*Experimental.* :doc:`acowl` whose agents skip most exchanges with neighbors
that have different data. An agent decides **whether** to exchange models, not
only with whom.

Fingerprints
----------------

Before training, each agent passes its training examples through the shared
starting model without its last linear layer. That encoder is untrained and
every agent already holds it, so it costs no training and no messages. The
fingerprint of agent ``i`` is the mean embedding :math:`s_i`, the total
variance :math:`V_i` of the embeddings, and the number of examples
:math:`n_i`. It uses no labels. Neighbors exchange fingerprints once, and

.. math::

   D_{ij} = \frac{\max\left(0,\ \|s_i - s_j\|^2 - V_i/n_i - V_j/n_j\right)}{(V_i + V_j)/2}

is the difference between their data that sampling noise does not explain. It
is close to 0 for IID data.

Exchanges
-------------

Training, partner sampling, and the pairwise update with the
Metropolis-Hastings weight :math:`w_{ij} = 1 / (1 + \max(d_i, d_j))` are those of
:doc:`acowl`. The degrees are those of the network, whether or not a pair often
skips its exchanges. There is no ``epsilon`` and no step size warmup. The pair exchanges models with probability

.. math::

   a_{ij} = \gamma + (1 - \gamma)\, e^{-\beta D_{ij}}

where ``distance_sensitivity`` is :math:`\beta` and
``minimum_exchange_probability`` is :math:`\gamma`. A skipped interaction
sends nothing, but counts as one of the ``H`` interactions of the round, so
SWANS communicates less than ACowL when data differ. With the optional
``exploration_rounds`` ``R``, the minimum starts at 1 and falls linearly to
:math:`\gamma` over the agent's first ``R`` local rounds.

With :math:`\gamma = 0`, agents with different data may never exchange models. A
run therefore ends once it has reached its training and time budgets, even if it
sent too little to reach the byte and message budgets. Comparisons at a budget
leave out the runs that did not reach it.

- **Model ownership**: one model per agent.
- **Communication**: one degree and one fingerprint per neighbor at the start, then as
  :doc:`acowl` for the exchanges that take place.
- **Applicable budgets**: all four, but a run may end without reaching bytes and
  messages.
- **Topology**: required.
- **Starting weights**: must be shared, or fingerprints are not comparable.
- **Limitation**: agents with the same inputs but different labels for them
  look alike.

Implementation: ``royalflushlab.algorithms.swans.SwansAlgorithm`` and
``royalflushlab.algorithms.fingerprint``.
