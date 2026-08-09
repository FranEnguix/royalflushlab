``local``
=========

Reference baseline: each agent trains only on its own partition, without
sharing parameters with any other agent.

- **Model ownership**: one model per agent (``agent_models()`` returns
  every ``a1..an``).
- **Round**: one global round = every agent completes ``local_epochs`` of
  local training. Agents train in an arbitrary order within the round
  since there is no cross-agent interaction; the round is atomic for
  budget-crossing purposes.
- **Communication**: none. ``local`` never produces a message and ignores
  ``communication_bytes``/``message_count``.
- **Applicable budgets**: ``training_examples``, ``algorithm_time_seconds``
  only.
- **Topology**: not required.
- **Evaluation**: every agent's model is evaluated (validation, using that
  agent's own held-out split, and global test) at the end of every round.

Implementation: ``royalflushlab.algorithms.local.LocalAlgorithm``.
