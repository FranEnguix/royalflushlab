``sim_sacowal_kappa`` / ``dis_sacowal_kappa`` -- Sim-/Dis-SACowaL-kappa
============================================================================

Extends :doc:`acowl` with the same semantic coalition machinery (including
the orientation parameter :math:`\eta \in \{\mathrm{sim}, \mathrm{dis}\}`)
as :doc:`sacoal_kappa`: pairwise interactions use MH edge weights (no
``epsilon`` state, no consensus-step warmup), but partner selection is
biased toward a per-agent TopK coalition over the orientation score
:math:`q_{i,\eta}`.

Setup: semantic bootstrap only
-----------------------------------

Since there is no MH warmup phase (weights are exchanged once at
``topic=degree_initial_exchange`` and cached, as in :doc:`acowl`), the
only setup step is the **semantic bootstrap**: every agent trains for
``params.bootstrap_epochs`` from its initial model, then exchanges
models with every neighbor once to initialize its full compatibility
cache ``sigma_i(j) = s(theta_i, theta_j)`` using one of
``params.similarity_function`` in ``{cosine, pearson, euclidean}`` (each
bounded to ``[0, 1]`` with a ``1e-12`` safeguard). This exchange is
distinct from the degree exchange and happens once, before the first
training round.

Per-round coalition and biased sampling
--------------------------------------------

Identical to :doc:`sacoal_kappa`:

.. math::

   q_{i,\eta}^{(t)}(j) =
   \begin{cases}
     \sigma_i^{(t)}(j) & \eta = \mathrm{sim} \\
     1 - \sigma_i^{(t)}(j) & \eta = \mathrm{dis}
   \end{cases}, \qquad
   m_i = \lceil \kappa\, |N_i| \rceil, \qquad
   \mathcal{C}_{i,\eta} = \{a_i\} \cup \operatorname{TopK}(N_i, q_{i,\eta}, m_i)

(``params.kappa`` in ``(0, 1]``; deterministic ascending-agent-ID
tie-break). ``sim_sacowal_kappa`` prioritizes the most compatible
neighbors, ``dis_sacowal_kappa`` the least compatible. Partner sampling
places probability mass ``params.intra_coalition_probability`` on the
intra-coalition set (uniform within it) and the remainder on the
out-of-coalition set (uniform within it), with degenerate-partition
fallback to uniform sampling over the non-empty side.

At each interaction, only the contacted pair's cache entries are
refreshed before the MH pairwise update
:math:`\theta_i \leftarrow (1 - w_{ij})\,\theta_i + w_{ij}\,\theta_j`
(symmetrically for :math:`j`) is applied, using the cached MH weight
:math:`w_{ij} = 1 / (1 + \max(d_i, d_j))`. With ``kappa = 1`` coalition
bias disappears (regardless of orientation) and partner selection reduces
to plain ACowL sampling.

- **Model ownership**: one model per agent.
- **Communication**: one degree exchange at initialization, then one
  model message per direction per interaction (2 messages total) plus the
  one-time semantic bootstrap exchange.
- **Applicable budgets**: all four.
- **Topology**: required.

Implementation: ``royalflushlab.algorithms.sacowal_kappa.SacowalKappaAlgorithm``,
sharing bootstrap/coalition/orientation machinery with the other coalition
algorithms via ``royalflushlab.algorithms._coalition_common``.
