``centralized``
================

Reference baseline: one model trained on the union of every agent's
training partition (measures the quality attainable with no partitioning
at all).

- **Model ownership**: one model, owner id ``centralized``.
- **Round**: one global round = one training pass of ``local_epochs``
  epochs over the pooled dataset.
- **Communication**: none.
- **Applicable budgets**: ``training_examples``, ``algorithm_time_seconds``
  only.
- **Topology**: not required.
- **Validation data**: since there is no natural per-agent split, a
  validation set is carved from the pooled training data using the same
  deterministic partitioner used for agents (called with ``num_agents=1``),
  reusing its minimum-sample/retry guarantee.
- **Evaluation**: the single model is evaluated (validation and global
  test) at the end of every round.

Implementation: ``royalflushlab.algorithms.centralized.CentralizedAlgorithm``.
