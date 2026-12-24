``sim_sacoal_kappa`` / ``dis_sacoal_kappa`` -- Sim-/Dis-SACoaL-kappa
========================================================================

Extends :doc:`acol` with semantic partner selection: pairwise consensus is
retained, but partners are preferentially sampled from a coalition built
from a per-agent compatibility cache and an **orientation** parameter
:math:`\eta \in \{\mathrm{sim}, \mathrm{dis}\}` that decides whether the
coalition prioritizes the most or the least compatible neighbors. Both
orientations share one driver
(``royalflushlab.algorithms.sacoal_kappa.SacoalKappaAlgorithm``); ``eta``
is fixed by which of the two registry keys is selected, not a user-facing
parameter.

Setup: warmup then semantic bootstrap
------------------------------------------

1. The same consensus-step warmup as :doc:`col`/:doc:`acol`
   (``params.consensus_step_warmup_iterations``).
2. A **semantic bootstrap**: every agent trains for
   ``params.bootstrap_epochs`` from its initial (pre-warmup) model, then
   exchanges models with every neighbor once to initialize its full
   compatibility cache ``sigma_i(j) = s(theta_i, theta_j)`` (also
   refining ``epsilon`` alongside, since this exchange is structurally
   identical to a warmup sweep). ``s`` is one of three normalized
   compatibility functions (``params.similarity_function``:
   ``cosine``, ``pearson``, or ``euclidean``), each bounded to ``[0, 1]``
   with a ``1e-12`` numerical safeguard against near-zero
   norms/variances. It compares the trained weights only, not the running
   statistics and batch counters of batch normalization.

What the similarity compares
-------------------------------

``params.similarity_basis`` is optional and applies to all eight coalition variants:

- ``model`` (the default) compares the current models. A pair's score is refreshed
  at each of its exchanges.
- ``initial_training`` compares how each model changed during the semantic
  bootstrap, :math:`s(\theta_i - \theta_i^{0},\, \theta_j - \theta_j^{0})`, where
  :math:`\theta^{0}` are the weights before it. Scores are measured once and kept, so
  the ranking of neighbors, and each agent's coalition, do not change during the run.

Both send the same messages. With shared starting weights and frequent exchanges,
all models soon become almost equal, so ``model`` scores are close to 1 and
mostly reflect when a pair last met. A ``tau`` below about 0.99 then puts every
neighbor in a Sim coalition and none in a Dis one, and partners are random.

Orientation score
---------------------

Every round, the raw compatibility cache is turned into an orientation
score before ranking:

.. math::

   q_{i,\eta}^{(t)}(j) =
   \begin{cases}
     \sigma_i^{(t)}(j) & \eta = \mathrm{sim} \\
     1 - \sigma_i^{(t)}(j) & \eta = \mathrm{dis}
   \end{cases}

``sim_sacoal_kappa`` (:math:`\eta = \mathrm{sim}`) therefore prioritizes
the most compatible neighbors, exactly as the original SACoaL-kappa did;
``dis_sacoal_kappa`` (:math:`\eta = \mathrm{dis}`) prioritizes the *least*
compatible (most dissimilar) neighbors instead.

Per-round coalition and biased sampling
--------------------------------------------

After training, each round recomputes a TopK coalition from the current
orientation score:

.. math::

   m_i = \lceil \kappa\, |N_i| \rceil, \qquad
   \mathcal{C}_{i,\eta} = \{a_i\} \cup \operatorname{TopK}(N_i, q_{i,\eta}, m_i)

(``params.kappa`` in ``(0, 1]``; ties broken deterministically by
ascending agent identifier). The coalition splits ``N_i`` into an
intra-coalition set :math:`I_i` and an out-of-coalition set
:math:`O_i`. A partner is then sampled with probability mass
``params.intra_coalition_probability`` on :math:`I_i` (uniform within it)
and the remainder on :math:`O_i` (uniform within it); a degenerate
partition (one empty side) samples uniformly over the non-empty side.

At each interaction, with ``similarity_basis: model``, only the contacted
pair's cache entries are refreshed (``sigma_i(j) = sigma_j(i) = s(theta_i, theta_j)``, computed
before the pairwise update mutates either model), then the ordinary ACoL
pairwise ``epsilon`` update is applied. With ``kappa = 1`` every neighbor
is in the coalition regardless of orientation, and partner selection
reduces to plain ACoL sampling.

- **Model ownership**: one model per agent.
- **Applicable budgets**: all four.
- **Topology**: required.

Implementation: ``royalflushlab.algorithms.sacoal_kappa.SacoalKappaAlgorithm``,
sharing bootstrap/coalition/orientation machinery with the other coalition
algorithms via ``royalflushlab.algorithms._coalition_common``.
