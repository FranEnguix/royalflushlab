Round semantics and evaluation cadence
=======================================

Two round coordinates
------------------------

Royal Flush Lab uses exactly two round columns, never a synchronization-
specific ``round`` column with different meanings per algorithm:

- ``global_round``: populated for algorithms with a shared learning round
  (``local``, ``centralized``, ``fedavg``, ``fedprox``, ``col``, ``cowl``).
- ``local_round``: populated for an identified agent in asynchronous
  algorithms (``acol``, ``acowl``, ``sim_sacoal_kappa``, ``dis_sacoal_kappa``,
  ``sim_sacoal_tau``, ``dis_sacoal_tau``, ``sim_sacowal_kappa``,
  ``dis_sacowal_kappa``, ``sim_sacowal_tau``, ``dis_sacowal_tau``).

An asynchronous whole-system aggregate has neither coordinate and is keyed
only by ``checkpoint_id``. Royal Flush Lab never invents a synthetic global
round for an asynchronous algorithm.

Evaluation cadence
---------------------

All documented scalar metrics are evaluated:

- once at the very start, before any training (``evaluation_reason=initial``),
- at the end of every completed global round (synchronous algorithms) or
  every completed agent-local round (asynchronous algorithms)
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

Why this matters for asynchronous algorithms
-----------------------------------------------

Because agents can be at different local rounds at any given moment, a
per-agent scalar trajectory is not directly comparable across agents or
across runs by local round alone. Cross-run and cross-agent comparison
instead uses the shared coordinates: ``algorithm_elapsed_seconds``,
``wall_time_seconds``, ``cumulative_optimizer_steps``,
``cumulative_message_count``, and ``cumulative_communication_bytes`` (see
:doc:`analysis`).
