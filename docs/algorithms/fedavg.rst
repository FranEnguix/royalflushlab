``fedavg``
==========

Centralized coordinator-based federated learning: a server broadcasts one
global model, every agent trains locally starting from it, and the server
averages the updates weighted by each agent's local training-sample count.

- **Model ownership**: one server model (owner id ``server``) plus a
  working copy per agent, reset from the server model at the start of
  every round.
- **Round**: broadcast (``topic=initial_model_distribution`` for round 1,
  ``server_broadcast`` afterwards) -> every agent trains locally -> every
  agent uploads (``topic=client_update``) -> the server computes
  ``theta_new = sum_i (n_i / N) * theta_i`` (sample-weighted average, where
  ``n_i`` is agent ``i``'s completed training-sample count for the round
  and ``N`` is their sum).
- **Communication**: one broadcast message and one upload message per
  agent per round (the model payload).
- **Applicable budgets**: all four.
- **Topology**: not required (star topology is implicit in the
  server/agent structure, not a configurable graph).
- **Evaluation**: the server model is evaluated (validation, using the
  concatenation of every agent's own validation split, and global test) at
  the end of every round.

Implementation: ``royalflushlab.algorithms.fedavg.FedAvgAlgorithm``
(shares its coordinator machinery with :doc:`fedprox` via
``royalflushlab.algorithms._fed_common.FedCoordinatorAlgorithm``).
