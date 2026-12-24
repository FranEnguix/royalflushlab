Budget-driven termination
=========================

Royal Flush Lab has **no configured round limit**. Every algorithm's
natural global- or local-round loop runs until every budget applicable to
that algorithm has been reached. Rounds are activity coordinates, not
termination horizons.

The four budgets
-------------------

.. code-block:: yaml

   budgets:
     training_passes: 150
     algorithm_time_seconds: 26
     communication_bytes: 36000000
     message_count: 2700

- ``training_examples``: total minibatch training examples processed,
  summed across every model owner (not a step/round count, which would be
  ambiguous once compared across experiments with different ``batch_size``
  values -- one "step" is one minibatch update regardless of how many
  examples it contains). Give it as ``training_passes``, a number of passes
  over the run's training data, or directly as ``training_examples``. With
  passes, algorithms that work in whole rounds stop exactly on the budget, and
  asynchronous ones at most one local training later. An absolute number that is
  not a multiple of a round lets the round-based algorithms train longer than
  the asynchronous ones. ``training_passes`` must be a multiple of
  ``local_epochs``.
- ``algorithm_time_seconds``: pausable algorithm-time (see below).
- ``communication_bytes``: total raw application-level payload bytes sent.
- ``message_count``: total unidirectional payload transmissions.

Applicability
---------------

``local`` and ``centralized`` never exchange model or control payloads, so
they use only ``training_examples`` and ``algorithm_time_seconds``. Every
other algorithm (``fedavg``, ``fedprox``, and every Consensus-learning /
Consensus-weighted-learning variant) uses all four. A successful run has
reached every budget applicable to its algorithm, with one exception:
``swans`` may send almost nothing when agents' data differ, so its runs end
once they reach the training and time budgets.

Because a run goes on until its last budget, one value that is too high makes
every run longer. :doc:`comparison_protocol` explains how to choose them.

Algorithm time vs. wall time
-------------------------------

Two independent clocks run for every experiment:

- **Algorithm-time** (``algorithm_elapsed_seconds``): a *pausable* clock
  that measures only algorithm work: consensus-step warmup, semantic
  bootstrap, local training, consensus/aggregation, and degree exchange.
  It is explicitly paused during metric evaluation, confusion-matrix
  computation, CSV writes, and model serialization.
- **Wall-time** (``wall_time_seconds``): a continuously running clock
  covering true end-to-end execution, including that same instrumentation
  overhead, resource sampling, and carbon tracking.
  The process warmup and the startup of the energy tracker happen before
  this clock starts.

Because ``algorithm_time_seconds`` is measured against real wall-clock
time, it is **hardware-dependent and not deterministically replayable**
across different machines; comparisons using it are only valid under
matching hardware/environment conditions. Every other source of randomness
in Royal Flush Lab is fully deterministic from the run seed (see
:doc:`determinism`) — this is the one exception, and it is intentional:
the whole point of the budget is to measure real compute cost.

``algorithm_time_seconds`` (the budget/config name and the one-row
``common/run_summary.csv`` field) and ``algorithm_elapsed_seconds`` (the
per-event column in ``common/timings.csv`` and ``common/resource_metrics.csv``)
name the *same* pausable clock, sampled at two different granularities: one
cumulative value at run end, one point-in-time snapshot per timeline event.
They are not different clocks and are never expected to diverge from each
other; ``wall_time_seconds`` is the genuinely different, never-paused clock
that the "Algorithm time vs. wall time" comparison is against. A wide,
mostly-flat metric-vs-time curve (the metric saturates early relative to the
full budget) can make the algorithm-time and wall-time plots look visually
similar even though the two x-axes are numerically distinct throughout —
compare the raw ``algorithm_elapsed_seconds``/``wall_time_seconds`` columns
in ``timings.csv`` directly if an exact difference needs to be confirmed.

Reached-budget checkpoints
-------------------------------

A run does not stop at the *first* budget it reaches: it stops once *every*
applicable budget has been reached, and different budgets are typically
first crossed at different points within the same run (e.g.
``training_examples`` may saturate long before ``algorithm_time_seconds``
does). Each budget's own first-crossing is recorded independently in
``checkpoints/checkpoint_manifest.csv`` (one row per ``checkpoint_kind`` in
``training_work``/``algorithm_time``/``communication_bytes``/
``message_count``, with ``checkpoint_target``/``checkpoint_actual``), so a
"training_examples reached, algorithm_time_seconds not yet reached" state is a
real, addressable intermediate point in the run's history, not something
that could describe the run's *final* outcome.
:func:`royalflushlab.analysis.aggregate.load_budget_run_summary` builds a
summary anchored to one of these per-budget checkpoints (never the
``"last"`` checkpoint, which different algorithms reach after wildly
different total resource consumption): quality metrics are averaged across
every evaluation from the start of the run up to that checkpoint, and
cumulative/resource fields are read at the checkpoint itself. Every
comparison table and plot -- including
:func:`royalflushlab.analysis.plots.plot_reached_budget_distribution` --
is built from this, only over runs that actually reached that particular
budget, never substituting a run's final checkpoint for one it never
reached.

Atomic crossing
-----------------

Budget crossings are checked after every **complete atomic action**:

- For algorithms with a shared ``global_round`` (``local``, ``centralized``,
  ``fedavg``, ``fedprox``, ``col``, ``cowl``), the atomic unit is one whole
  round (training plus every consensus interaction in that round). A
  checkpoint never exposes a partially completed round.
- For asynchronous algorithms (``acol``, ``acowl``, and the coalition
  variants), the atomic unit is one discrete event: one agent's pending
  local training, or one pairwise consensus interaction.
- Consensus-step warmup and semantic bootstrap are themselves each treated
  as one atomic action (see :doc:`determinism` for why this is coarser
  than a per-sweep/per-pairwise-exchange granularity).

When several budgets are crossed by the same atomic action, they all
attach to the same evaluated system-state snapshot and the same
``checkpoint_id`` — never to separately captured states.
