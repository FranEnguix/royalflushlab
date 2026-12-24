Configuration files
===================

Experiment grid YAML
---------------------

``rfl init`` writes the authoritative grid template (``schema_version: 1``).
It has five top-level keys: ``schema_version``, ``project``, ``runtime``,
and ``grid``. Everything a study can sweep lives under ``grid``:

- ``workload``: a list of atomic ``{dataset, model}`` pairs. Dataset/model
  compatibility is validated against the registries in :doc:`datasets` and
  :doc:`models`.
- ``data_distribution``: ``{name: iid}``, ``{name: dirichlet, alpha: ...}``, or
  ``{name: groups, num_groups: ..., majority_share: ...}`` (see :doc:`datasets`).
- ``num_agents``: the agent count.
- ``training``: shared trainer configuration (``local_epochs``,
  ``optimizer``, ``loss``, ``lr``, ``weight_decay``, ``batch_size``), plus
  the optional ``initial_weights``. ``shared``, the default, starts every
  agent, server, and centralized model from the same weights for a given run
  seed. ``per_agent`` gives each agent its own starting weights, which makes
  averaging their models much less effective.
- ``budgets``: the four comparison-budget targets (see :doc:`budgets`).
- ``topology``: crossed only with algorithms that require a communication
  graph (see :doc:`topology`); omitted entirely when every swept algorithm
  is topology-free.
- ``algorithm``: a list of algorithm entries, either a bare name
  (``local``) or ``{name: ..., params: {...}, lr: ...}``. The optional ``lr``
  replaces ``training.lr`` for that algorithm. Algorithms with different ``lr``
  values stay in the same comparison cell, which is what a comparison of tuned
  algorithms needs.

``runtime.runs`` is a repeat count, not a grid dimension: repeated runs
(one per seed, ``base_seed, base_seed + 1, ..., base_seed + runs - 1``) are
executed inside one concrete experiment, not expanded as separate files.

Expansion rules
----------------

Expansion is a uniform, recursive rule applied everywhere under ``grid``:

- **A scalar is one choice.**
- **A list is a sweep axis**: every element is an alternative, and the
  final concrete experiments are the cartesian product across every axis.
  A list element can itself be a mapping containing further lists, which
  are expanded recursively (for example, sweeping ``model.dropout`` inside
  one workload alternative).
- **A mapping is expanded as the cartesian product of its own keys'
  expansions.**

The one documented exception: ``topology`` is crossed only with algorithms
that require a communication graph (``col``, ``cowl``, ``acol``, ``acowl``,
``sim_sacoal_kappa``, ``dis_sacoal_kappa``, ``sim_sacoal_tau``,
``dis_sacoal_tau``, ``sim_sacowal_kappa``, ``dis_sacowal_kappa``,
``sim_sacowal_tau``, ``dis_sacowal_tau``); topology-free
algorithms (``local``, ``centralized``, ``fedavg``, ``fedprox``) are
expanded exactly once regardless of how many topology alternatives are
swept.

Expressions over ``num_agents``, ``graph_diameter``, and ``num_edges``
-----------------------------------------------------------------------

Anywhere a plain integer is expected (an algorithm's ``params``, e.g.
``consensus_iterations``, or a topology field, e.g. ``k``), a quoted
string may instead be a small arithmetic expression over one or more
bound names: ``+``, ``-``, ``*``, ``//`` (floor division, never ``/``,
which would produce a float), parentheses, integer literals, and a bound
name -- for example ``"num_agents * 2"`` or ``"2 * (num_agents // 4)"``.
Nothing else is accepted (no function calls, attributes, or other names),
so this can never evaluate arbitrary code. A malformed expression, or one
that references a name unavailable in its context, is reported as a
skipped combination, the same as any other invalid combination, rather
than raising. A value that is not a string, or a string that mentions
no bindable name at all (e.g. ``similarity_function: cosine``),
passes through completely unchanged.

Three names may be bound:

- ``num_agents`` -- always available, resolved as soon as this
  combination's concrete ``num_agents`` value is known
  (``royalflushlab.config.grid``), so a value like
  ``consensus_iterations`` scales automatically with agent count instead
  of needing one literal per swept ``num_agents`` alternative.
- ``graph_diameter`` -- available only for algorithms that require a
  topology, resolved once this combination's concrete topology graph is
  built (deterministically, no disk I/O needed at expansion time) and its
  diameter computed. The authoritative template uses it for ``col``'s
  ``consensus_step_warmup_iterations``: the number of consensus rounds
  needed for a value to propagate across the whole graph is bounded by
  its diameter, not by agent count alone. Referencing ``graph_diameter``
  for a topology-free algorithm, or for a topology with
  ``seed_policy: per_run`` (whose structure -- and hence diameter -- can
  differ across run seeds within one concrete experiment, which has
  exactly one resolved value shared by every seed) is reported as a
  skipped combination with a clear reason, never silently resolved to an
  unrepresentative value.
- ``num_edges`` -- the number of connections in the topology, available for the
  same algorithms. It is the same for every seed of a ``per_run`` topology. Use
  it to match the communication of synchronous and asynchronous algorithms (see
  :doc:`comparison_protocol`).

Validation and invalid combinations
--------------------------------------

Before any file is written, every resolved combination is validated:
unknown fields, invalid ranges, incompatible dataset/model pairs, invalid
topology parameters (for example an odd ``k`` for ``small_world``),
invalid coalition parameters (``kappa`` in ``(0, 1]``, ``tau`` in
``[0, 1]``), nonpositive budgets, and infeasible agent/data combinations
(fewer than 10 trainable samples per agent) are all rejected.

By default, expansion is **transactional**: if any combination is invalid,
``queue/`` is left completely unchanged and every invalid combination is
reported. ``rfl expand --skip-invalid`` writes the valid combinations and
reports every skipped one instead.

Expansion also warns about valid grids that would not compare algorithms fairly:
``consensus_iterations`` that make the synchronous and asynchronous algorithms
communicate different amounts, and networks where ``col`` never converges.

Concrete experiment YAML
--------------------------

``rfl expand`` writes one fully-resolved YAML file per combination, named:

.. code-block:: text

   {project_name}__n{num_agents:03d}__{algorithm_name}__{topology_if_any}__{uuid7}.yml

for example ``thesis_baselines__n010__fedavg__0198f0b6-....yml`` or
``thesis_baselines__n005__acol__ring__0198f0b6-....yml``. A concrete
experiment contains no sweep lists, anchors, merge keys, or round limit; it
is the single, immutable source of truth for one comparison-cell member,
and is later copied verbatim into ``runtime/`` and then into
``output/.../experiment.yml``.

It additionally materializes the schema-versioned, non-configurable
evaluation/best-model policy (validation split, ``f1_macro``, earlier wins
an exact tie) described in :doc:`checkpoints`.
