Deterministic scheduler and RNG substreams
===========================================

The run seed is the only persisted seed
-------------------------------------------

A concrete experiment's ``runtime.base_seed`` and ``runtime.runs`` produce
the run seeds ``base_seed, base_seed + 1, ..., base_seed + runs - 1``. The
run seed (``run_seed{N}``, the directory name of a run) is the **sole
persisted seed** for that run: every random decision inside the run is
re-derived from it through a documented, named substream, never from a
single shared mutable RNG.

Named substreams
-------------------

``royalflushlab.randomness.substream(run_seed, *path)`` builds a
:class:`numpy.random.Generator` from a :class:`numpy.random.SeedSequence`
keyed by ``(run_seed, path)``. Different paths are statistically
independent by construction; the same ``(run_seed, path)`` always
reproduces the same stream. String path components are hashed with SHA-256
(not Python's process-randomized :func:`hash`) so streams are stable
across processes and interpreter versions.

Named wrappers, each with its own independent namespace:

======================================  ================================================
Substream                                 Used for
======================================  ================================================
``data_partition``                        Agent data partitioning (IID/Dirichlet), one
                                           draw per deterministic retry attempt.
``global_split``                          The one-time stratified global split for
                                           datasets without a built-in train/test split
                                           (Dry Bean).
``model_init``                            Model parameter initialization, shared by all
                                           agents unless ``initial_weights: per_agent``.
``data_loader``                           Per-owner, per-call mini-batch shuffling and
                                           any operator-level randomness (dropout).
``scheduler``                             The discrete-event scheduler's agent-activation
                                           draws (asynchronous algorithms).
``partner_selection``                     Per-agent uniform partner sampling
                                           (ACoL/ACowL/SACoaL/SACowaL warmup and
                                           non-coalition consensus).
``coalition_selection``                   Per-agent coalition-biased partner sampling.
``topology_variation`` /
``topology_per_run_seed``                 Deterministic per-run topology seed derivation
                                           for ``seed_policy: per_run``.
======================================  ================================================

Every substream is constructed **once** at the start of a run/algorithm
and reused for every subsequent draw for its purpose; a fresh substream is
never re-derived per draw, since re-deriving from the same
``(run_seed, path)`` would replay the identical first value every time.

Deterministic discrete-event scheduler
------------------------------------------

Asynchronous algorithms use ``royalflushlab.scheduler.discrete_event
.DiscreteEventScheduler``, which draws the next acting agent uniformly at
random from its own dedicated ``scheduler`` substream, independent of
partner-selection substreams. Version 1 implements no client-speed,
latency, dropout, or availability heterogeneity model (there is nothing in
the grid schema to configure one with), so every agent with outstanding
work is always equally eligible.

**Tie-breaking rule**: every sampling function (agent activation, uniform
partner selection, coalition-biased partner selection, TopK coalition
construction) sorts its candidate set before drawing, so the result
depends only on the logical candidate set, never on incidental
set/dict iteration order.

What is *not* deterministically replayable
----------------------------------------------

``algorithm_elapsed_seconds`` and ``wall_time_seconds`` are real
wall-clock measurements (see :doc:`budgets`) and are the one documented
exception to full determinism: they are hardware-dependent, and the exact
number of rounds/events an algorithm takes to cross ``algorithm_time_seconds``
can vary slightly between runs of the same seed on different hardware (or
even the same hardware under different load). On a CPU, every other logical
quantity — which examples an agent trains on, model initialization,
scheduler/partner/coalition selection, messages, checkpoint selection — is
fully reproducible from the run seed.

On a GPU, partitioning, initialization, and scheduling are the same as on a
CPU, but trained parameters are not: dropout draws from the device's own
random stream, and Royal Flush Lab does not force deterministic GPU kernels.
Coalitions are built by comparing trained parameters, so the coalition
algorithms can also choose different partners on different devices (see
:doc:`limitations`). Compare algorithms on one device only.
