Checkpoints
==============

The ``checkpoints/`` directory stores **only parameter checkpoints**: a
``state_dict`` of trainable tensors per stored state. It never stores
optimizer state, scheduler state, RNG state, training batches, or any
other resumable-execution state -- a checkpoint cannot be used to resume
training, only to re-evaluate or re-inspect a model at a past state.

Logical checkpoint kinds
------------------------------

Every communicating algorithm defines six logical checkpoint kinds:

- ``training_work`` -- the state at which the ``training_examples`` budget
  target was reached.
- ``algorithm_time`` -- the state at which the ``algorithm_time_seconds``
  budget target was reached.
- ``communication_bytes`` -- the state at which the
  ``communication_bytes`` budget target was reached.
- ``message_count`` -- the state at which the ``message_count`` budget
  target was reached.
- ``best`` -- the strict-improvement-tracked best validation state (see
  below).
- ``last`` -- the state at which every budget applicable to the
  algorithm has been reached (run termination).

``local`` and ``centralized`` omit the two communication-related kinds
(they ignore communication budgets entirely; see :doc:`budgets`).

Physical file deduplication
--------------------------------

When several logical kinds identify the *same* evaluated state (for
example, two budget targets crossed by the same atomic action, or
``best`` and ``last`` coinciding), Royal Flush Lab stores **one** physical
``.pt`` file and confusion matrix, and maps every corresponding kind to
that shared ``checkpoint_id`` in the manifest. The number of manifest
rows can therefore exceed the number of physical files on disk.

Parameter filenames encode the checkpoint and owner:

.. code-block:: text

   checkpoint__e000137__a1.pt
   checkpoint__e000137__server.pt
   checkpoint__e000137__centralized.pt

``checkpoints/checkpoint_manifest.csv`` records, per row: ``run_id``,
``model_owner_id``, ``checkpoint_kind``, ``checkpoint_id``, ``filename``,
the requested ``checkpoint_target`` and observed ``checkpoint_actual``
(budget kinds only), the source ``global_round``/``local_round``/
``consensus_iteration``, and, for ``best`` rows only,
``selection_split``/``selection_metric_name``/``selection_metric_value``.

Best-model selection policy
--------------------------------

The schema-versioned default, resolved into every concrete
``experiment.yml`` (the grid itself carries no logging/selection block):

- ``split = validation``
- ``metric = f1_macro``
- ``tie_break = earlier`` (the first candidate reaching a value wins an
  exact tie; a later candidate must show a **strict** improvement to
  replace it)

Selection considers every end-of-round validation evaluation and every
additional budget evaluation. During execution the runner retains only
the current best candidate per model owner (not every round's
parameters), so memory cost does not grow with round count. Replacing
the best candidate, evaluating a stored state, and serializing
parameters are instrumentation activities and do not advance
``algorithm_elapsed_seconds`` (see :doc:`determinism` and
:doc:`budgets` for the pausable-clock semantics this relies on).

``last`` is always the final terminating state, independent of quality --
it is retained only for run-completion bookkeeping (queue lifecycle
success detection, the artifact contract). Different algorithms reach it
(every applicable budget crossed) after wildly different total resource
consumption, so it is never a fair basis for comparison; no analysis
table or plot reads it (see :doc:`analysis`, "Unit of analysis").
``best`` likewise exists only as a labelled deployment artifact ("the
model you would actually deploy") and is never used for comparison
either, since it is chosen using validation-split information. Every
comparison instead uses the matching budget-kind checkpoint via
``royalflushlab.analysis.aggregate.load_budget_run_summary``.

Implementation: ``royalflushlab.artifacts.checkpoints`` (the
``CheckpointManager`` class) and ``royalflushlab.artifacts.checkpoint_manifest``.
