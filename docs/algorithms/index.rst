Algorithms
==========

Family terminology
-----------------------

Royal Flush Lab supports four algorithm families. The consensus-step
variable ``epsilon`` and the Metropolis-Hastings (MH) edge-weight
construction are **technical mechanisms**, not public family names.

- **Local and centralized reference baselines**: :doc:`local` (no
  collaboration) and :doc:`centralized` (one model on the pooled dataset).
- **Centralized coordinator-based federated learning**: :doc:`fedavg` and
  :doc:`fedprox`.
- **Consensus-learning** (synchronous/asynchronous/coalition, epsilon
  consensus step, consensus-step warmup): :doc:`col`, :doc:`acol`,
  :doc:`sacoal_kappa` (``sim_sacoal_kappa``/``dis_sacoal_kappa``),
  :doc:`sacoal_tau` (``sim_sacoal_tau``/``dis_sacoal_tau``).
- **Consensus-weighted learning** (synchronous/asynchronous/coalition,
  Metropolis-Hastings edge weights, no warmup): :doc:`cowl`, :doc:`acowl`,
  :doc:`sacowal_kappa` (``sim_sacowal_kappa``/``dis_sacowal_kappa``),
  :doc:`sacowal_tau` (``sim_sacowal_tau``/``dis_sacowal_tau``).

"Synchronous" and "asynchronous" describe execution mode, not a family
name. Coalition variants change partner selection while retaining the
corresponding pairwise mixing mechanism (epsilon or MH) of their family.

Orientation: Sim vs. Dis
-----------------------------

Every coalition algorithm (``sacoal_kappa``, ``sacoal_tau``,
``sacowal_kappa``, ``sacowal_tau``) is instantiated twice under an
orientation parameter :math:`\eta \in \{\mathrm{sim}, \mathrm{dis}\}`,
giving eight registered algorithms in total. Orientation controls which
neighbors a coalition prioritizes, via a shared orientation score:

.. math::

   q_{i,\eta}^{(t)}(j) =
   \begin{cases}
     \sigma_i^{(t)}(j) & \eta = \mathrm{sim} \\
     1 - \sigma_i^{(t)}(j) & \eta = \mathrm{dis}
   \end{cases}

``Sim-`` prefixed algorithms (``sim_sacoal_kappa``, ``sim_sacoal_tau``,
``sim_sacowal_kappa``, ``sim_sacowal_tau``) prioritize the *most*
compatible neighbors -- the original similarity-prioritizing behavior.
``Dis-`` prefixed algorithms (``dis_sacoal_kappa``, ``dis_sacoal_tau``,
``dis_sacowal_kappa``, ``dis_sacowal_tau``) prioritize the *least*
compatible (most dissimilar) neighbors instead, by ranking on
:math:`1 - \sigma` rather than :math:`\sigma`. Both orientations reuse the
same TopK/threshold coalition machinery, deterministic tie-breaking,
coalition-biased sampling, compatibility-cache refresh semantics, and
mixing-mechanism (epsilon or MH) pairwise update as their Sim/Dis
counterpart -- orientation is the only thing that differs.

Controls with random partners
---------------------------------

``random_sacoal`` and ``random_sacowal`` run SACoaL and SACowaL with every
neighbor in the coalition, so the partner is drawn uniformly at random. The
initial training, the first exchange of models, and the similarity computations
stay, so the only difference is that partners are not chosen. Comparing SACoaL
with ``random_sacoal`` shows the effect of choosing partners, and comparing
``random_sacoal`` with ``acol`` shows the effect of the initial training. Their
parameters are ``consensus_iterations``, ``bootstrap_epochs``, and, for
``random_sacoal``, ``consensus_step_warmup_iterations``.

Starting weights
--------------------

For a given run seed, every algorithm starts from the same weights, so they
differ only in how they train and communicate. ``initial_weights: per_agent``
in the ``training`` section changes this for all algorithms with one model
per agent, including the coalition algorithms, whose first compatibility
scores then also reflect the starting weights.

Shared interface
--------------------

Every algorithm implements the same small driver interface
(``royalflushlab.algorithms.base.Algorithm``):

- ``initialize()``: one-time setup (consensus-step warmup and/or semantic
  bootstrap, where applicable), returning an ``ActionResult``.
- ``run_next_action()``: performs exactly one atomic action (see
  :doc:`../budgets`) and returns an ``ActionResult`` describing training
  work, messages sent, and whether a round completed / an evaluation is
  due.
- ``agent_models()``: every currently-held model, keyed by owner id.
- ``round_kind`` / ``requires_topology``: structural metadata from the
  algorithm registry.

Algorithms never touch the budget controller, clocks, or artifact writers
directly; a driver (the run executor) feeds each ``ActionResult`` into
those systems, so algorithm behavior is identical whether or not it is
being budgeted, checkpointed, or logged.

.. toctree::
   :maxdepth: 1

   local
   centralized
   fedavg
   fedprox
   col
   cowl
   acol
   acowl
   sacoal_kappa
   sacoal_tau
   sacowal_kappa
   sacowal_tau
