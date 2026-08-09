``sim_sacowal_tau`` / ``dis_sacowal_tau`` -- Sim-/Dis-SACowaL-tau
======================================================================

Identical semantic bootstrap, MH edge weights, compatibility cache,
orientation parameter :math:`\eta`, and coalition-biased sampling policy
as :doc:`sacowal_kappa`. The only difference is coalition construction:
every neighbor whose orientation score reaches a threshold is included,
rather than a fixed count.

.. math::

   \mathcal{C}_{i,\eta} = \{a_i\} \cup \{a_j \in N_i : q_{i,\eta}(j) \geq \tau\}

- ``sim_sacowal_tau``: :math:`\sigma_i(j) \geq \tau`.
- ``dis_sacowal_tau``: :math:`\sigma_i(j) \leq 1 - \tau`.

(``params.tau`` in ``[0, 1]``). As with :doc:`sacoal_tau`, coalition size
varies across agents and over time as the cache is refreshed by
contacted-pair interactions.

- **Model ownership**: one model per agent.
- **Communication**: one degree exchange at initialization, then one
  model message per direction per interaction (2 messages total) plus the
  one-time semantic bootstrap exchange.
- **Applicable budgets**: all four.
- **Topology**: required.

Implementation: ``royalflushlab.algorithms.sacowal_tau.SacowalTauAlgorithm``.
