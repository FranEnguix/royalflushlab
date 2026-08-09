Extending Royal Flush Lab
============================

Every extension point is a registry lookup by string identifier, so
adding a new option never requires modifying the CLI, grid expander, or
run executor.

Adding an algorithm
------------------------

1. Add a driver module under ``src/royalflushlab/algorithms/`` that
   implements the ``Algorithm`` protocol
   (``royalflushlab.algorithms.base``): ``initialize()``,
   ``run_next_action()``, ``agent_models()``. Both methods return an
   ``ActionResult`` (training/communication/round-completion facts); the
   driver never touches the budget controller, clocks, or artifact
   writers directly -- the run executor consumes each ``ActionResult``.
2. If the algorithm shares a family's mechanism, reuse
   ``royalflushlab.algorithms._fed_common`` (server-coordinated
   averaging) or ``royalflushlab.algorithms._coalition_common``
   (semantic bootstrap, TopK/threshold coalition construction) rather
   than duplicating logic.
3. Register the algorithm's key, round kind
   (``global_round``/``local_round``), ``requires_topology``, and
   applicable-budget set in
   ``royalflushlab.registries.algorithms`` (also update
   ``aggregation_kind_for_algorithm``/``model_owner_id_for_algorithm``
   if it introduces a new model-ownership pattern).
4. Add unit tests under ``tests/unit/algorithms/`` and, if it introduces
   new communication topics or artifact rows, extend the relevant
   artifact schema tests.
5. Add a documentation page under ``docs/algorithms/`` following the
   existing pages' structure, and list it in
   ``docs/algorithms/index.rst``'s toctree.

Adding a dataset
--------------------

Add a loader in ``src/royalflushlab/data/`` following the shape of
``dry_bean.py``/``mnist.py``/``fashion_mnist.py``/``cifar10.py``: it must
return a bundle exposing ``classes`` (``ClassInfo`` entries matching
``classes.csv``) and train/validation/test tensors, and it must validate
that every class has at least one global-test sample before a run
begins. Register the dataset identifier in
``royalflushlab.registries.datasets``. Keep the real network call
behind a loading seam (see ``data/loader.py``) so tests can monkeypatch
it -- the test suite must remain hermetic (:doc:`testing`).

Adding a model
------------------

Add a builder in ``src/royalflushlab/models/`` (``mlp.py``, ``cnn.py``,
and ``mobilenet.py`` are the existing patterns) and register its
identifier and parameterization in
``royalflushlab.registries.models``. ``models/sizing.py`` computes the
per-parameter-tensor byte sizes used in ``model_sizes.csv``
(:doc:`artifacts`) -- a new model needs no special-casing there as long
as it exposes ordinary trainable ``nn.Parameter`` tensors.

Adding a partitioner or distribution policy
------------------------------------------------

Add the partitioning strategy in
``src/royalflushlab/data/partition.py``. Every partitioner must
guarantee at least ten training samples per agent, retrying
deterministically (capped at 100 attempts) using the ``data_partition``
named RNG substream (:doc:`determinism`) rather than reseeding ad hoc.
Log the resulting class distribution to ``data_partition.csv``.

Adding a topology
---------------------

Add generation logic in ``src/royalflushlab/topology/generate.py``
(programmatic topologies) or ``custom.py`` (user-supplied GML sources),
and register the identifier so ``rfl gen-graph`` and grid expansion can
select it. Topology resolution (``resolve.py``) must derive its
per-run seed deterministically from the ``topology_per_run_seed``
substream (or reuse the caller-provided seed for a custom source, never
copying the source file into the run artifact).

Adding a compatibility (similarity) function
--------------------------------------------------

Semantic coalition algorithms select ``params.similarity_function``
from a fixed registry of bounded ``[0, 1]`` functions (currently
``cosine``, ``pearson``, ``euclidean``), each guarded against
near-zero norms/variances with a ``1e-12`` safeguard. Add a new function
alongside these in ``royalflushlab.algorithms._coalition_common`` and
register its identifier the same way.

Adding a metric
--------------------

Add the computation to ``royalflushlab.evaluation`` using the class
ordering from ``classes.csv``, defining every macro metric over every
global-test class, and using ``0`` for an undefined precision/recall/F1
denominator (never a library default). Add the metric name to the
supported ``metric_name`` values written to ``agent_metrics.csv`` and
``global_metrics.csv`` (:doc:`artifacts`).

Adding an analysis table or plot
--------------------------------------

Add a function to ``royalflushlab.analysis.tables`` or
``royalflushlab.analysis.plots`` that accepts already-grouped
comparison-cell data (see ``royalflushlab.analysis.comparison_cell``
and ``aggregate.RunSummary``) and wire it into
``royalflushlab.analysis.analyze_cmd.run_analyze``. Never introduce a
second authoritative metric source -- derive everything from
``agent_metrics.csv``/``global_metrics.csv``/``confusion_matrices.csv``
via ``royalflushlab.analysis.csv_reader``.
