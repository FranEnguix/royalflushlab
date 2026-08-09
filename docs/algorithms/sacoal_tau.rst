``sim_sacoal_tau`` / ``dis_sacoal_tau`` -- Sim-/Dis-SACoaL-tau
==================================================================

Identical consensus-step warmup, semantic bootstrap, pairwise ``epsilon``
consensus, compatibility cache, orientation parameter :math:`\eta`, and
coalition-biased sampling policy as :doc:`sacoal_kappa`. The only
difference is coalition construction: every neighbor whose orientation
score reaches a threshold is included, rather than a fixed count.

.. math::

   \mathcal{C}_{i,\eta} = \{a_i\} \cup \{a_j \in N_i : q_{i,\eta}(j) \geq \tau\}

which, expanded via the shared orientation score
(:math:`q_{i,\eta}(j) = \sigma_i(j)` for Sim, :math:`1 - \sigma_i(j)` for
Dis), means:

- ``sim_sacoal_tau``: :math:`\sigma_i(j) \geq \tau` (most compatible
  neighbors above the threshold).
- ``dis_sacoal_tau``: :math:`\sigma_i(j) \leq 1 - \tau` (least compatible
  neighbors below the mirrored threshold).

(``params.tau`` in ``[0, 1]``). Unlike TopK, coalition size is not fixed:
it can vary across agents and over time as the cache changes. ``tau = 0``
includes every neighbor with a valid score under either orientation
(:math:`q_{i,\eta}(j) \geq 0` always holds); ``tau = 1`` includes only
neighbors at maximum orientation score (which, with continuous
compatibility scores, is typically none in practice under either
orientation, so a very high ``tau`` behaves like almost-pure exploration
outside the coalition).

- **Model ownership**: one model per agent.
- **Applicable budgets**: all four.
- **Topology**: required.

Implementation: ``royalflushlab.algorithms.sacoal_tau.SacoalTauAlgorithm``.
