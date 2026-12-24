Round semantics and evaluation cadence
=======================================

Two round coordinates
------------------------

Royal Flush Lab uses exactly two round columns, never a synchronization-
specific ``round`` column with different meanings per algorithm:

- ``global_round``: populated for algorithms with a shared learning round
  (``local``, ``centralized``, ``fedavg``, ``fedprox``, ``col``, ``cowl``).
- ``local_round``: populated for an identified agent in asynchronous
  algorithms (``acol``, ``acowl``, ``swans``, ``sim_sacoal_kappa``, ``dis_sacoal_kappa``,
  ``sim_sacoal_tau``, ``dis_sacoal_tau``, ``sim_sacowal_kappa``,
  ``dis_sacowal_kappa``, ``sim_sacowal_tau``, ``dis_sacowal_tau``).

An asynchronous whole-system aggregate has neither coordinate and is keyed
only by ``checkpoint_id``. Royal Flush Lab never invents a synthetic global
round for an asynchronous algorithm.

Evaluation cadence
---------------------

All documented scalar metrics are evaluated:

- once at the very start, before any training (``evaluation_reason=initial``),
- at the end of every completed global round, or, for asynchronous algorithms,
  at the first agent-local round that ends after another round's worth of
  training is complete: ``local_epochs`` passes over the training data
  (``round_end``),
- at any additional budget-boundary crossing that does not coincide with a
  round end (``budget``, or ``round_end_and_budget`` when both coincide),
- once more at the very end of the run (``final``), which becomes the
  ``last`` checkpoint.

An asynchronous end-of-local-round evaluation is a **coherent whole-system
snapshot**: every current agent model is (re-)evaluated and the global
aggregates are recomputed from that snapshot, not just the one agent whose
round completed. The same whole-system-snapshot rule applies to a
budget-triggered evaluation that does not coincide with a round end.

Every algorithm is therefore evaluated about equally often for the same
training, and has as many candidates for its ``best`` checkpoint. Evaluating
after every agent-local round, as earlier versions did, gave asynchronous
algorithms ``num_agents`` times as many. The score when a budget was reached
does not depend on this, because every budget has its own evaluation.

What "synchronous" means here
--------------------------------

In ``col`` and ``cowl``, an agent waits only for its neighbors: it needs their
models from the same consensus iteration, and nothing from other agents. In a
deployment, agents that are not connected can be in different rounds at the
same moment. An asynchronous algorithm exchanges with one neighbor at a time
and does not wait for the others.

Royal Flush Lab moves all agents of ``col`` and ``cowl`` through each round
together. This gives every agent the same model at each of its rounds as
waiting for neighbors only, because an update uses nothing else. It does not
reproduce agents being in different rounds at one moment, which can change
elapsed times and what each agent has completed when a budget is reached.

Why this matters for asynchronous algorithms
-----------------------------------------------

Because agents can be at different local rounds at any given moment, a
per-agent scalar trajectory is not directly comparable across agents or
across runs by local round alone. Cross-run and cross-agent comparison
instead uses the shared coordinates: ``algorithm_elapsed_seconds``,
``wall_time_seconds``, ``cumulative_optimizer_steps``,
``cumulative_message_count``, and ``cumulative_communication_bytes`` (see
:doc:`analysis`).
