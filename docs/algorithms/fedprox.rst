``fedprox``
===========

The same broadcast/train/upload/aggregate communication pattern as
:doc:`fedavg`, with a proximal term added to each agent's local loss:

.. math::

   F_i(\theta) + \frac{\mu}{2} \lVert \theta - \theta_{\text{reference}} \rVert^2

where ``theta_reference`` is the model the agent received at the start of
the current round (the server's broadcast state) and ``mu`` is the
algorithm's one required parameter (``params.mu``, must be positive).

- **Model ownership / round / communication / applicable budgets /
  topology**: identical to :doc:`fedavg`.
- **Aggregation**: sample-weighted averaging, unchanged from FedAvg — only
  the local objective changes.

Implementation: ``royalflushlab.algorithms.fedprox.FedProxAlgorithm``; the
proximal penalty itself is the independently unit-tested pure function
``royalflushlab.training.proximal.proximal_penalty``.
