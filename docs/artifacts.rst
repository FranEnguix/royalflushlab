Output artifacts
====================

A successful experiment is stored at::

   {output_dir}/{project_name}/{algorithm_id}/{dataset_id}/n{num_agents:03d}/{experiment_uuid7}/

with one subdirectory per run, named from its seed (``run_seed42``, ...).
An unsuccessful (failed, cancelled, or interrupted) experiment is never
written below ``output/``; its complete runtime directory, including
``status.json``/``failure.json``, is moved to
``{error_dir}/{experiment_uuid7}/`` instead.

All CSV files are uncompressed, UTF-8 without a byte-order mark,
comma-separated, single-header-row, ``\n``-terminated, use
``snake_case`` columns, ``.`` decimals, ISO-8601 UTC timestamps, and an
empty field for an unavailable scalar. Embedded JSON values use stable
key order and canonical agent ordering (``a1``, ``a2``, ..., ``a10``,
...). Physical timestamps describe local process execution; they are not
part of deterministic replay and do not represent simulated network
latency.

Royal Flush Lab uses exactly two round coordinates: ``global_round``
(``local``, ``centralized``, ``fedavg``, ``fedprox``, ``col``, ``cowl``)
and ``local_round`` (``acol``, ``acowl``, ``sim_sacoal_*``/``dis_sacoal_*``,
``sim_sacowal_*``/``dis_sacowal_*``).
An asynchronous aggregate row has neither coordinate and is keyed by
``checkpoint_id`` alone; there is never a synthetic global round for an
asynchronous algorithm.

Root-level files
---------------------

``experiment.yml``
   The exact, immutable resolved concrete experiment configuration that
   produced this artifact -- the sole persisted configuration file (no
   separate ``experiment_config.csv``).

``metadata.csv``
   A long key-value table of environment and package metadata. The
   ``runtime``/``device`` row names the device that ``auto`` chose. Contains
   no Git commit identifiers or checksums.

``classes.csv``
   Maps numeric class identifiers (as used in confusion matrices and
   ``data_partition.csv``) to human-readable dataset labels.

Per-run files (``run_seed{seed}/common/``)
-----------------------------------------------

``run_summary.csv``
   One row per successful run: ``run_id``, ``seed``,
   ``started_at_utc``/``finished_at_utc``, ``wall_time_seconds``,
   ``algorithm_time_seconds`` (pausable, budget-relevant),
   ``instrumentation_time_seconds``, ``training_time_seconds``,
   ``device``.

``data_partition.csv``
   Class counts per split and owner (``partition_scope`` = ``agent`` or
   ``global``; ``split`` = ``train``/``validation``/``test``). The
   untouched common test split has ``partition_scope=global`` and an
   empty ``agent_id``.

``timings.csv``
   Physical timestamps and durations for every algorithm activity and
   metric evaluation (``record_type`` = ``run_start``, ``global_round``,
   ``local_round``, ``consensus_iteration``, ``evaluation``,
   ``run_end``). Evaluation rows carry a unique ``checkpoint_id`` and an
   ``evaluation_reason`` (``initial``, ``round_end``, ``budget``,
   ``round_end_and_budget``, ``final``). Cumulative columns
   (``cumulative_message_count``, ``cumulative_communication_bytes``,
   ``cumulative_optimizer_steps``, ``cumulative_training_samples``) give
   the actual observed values at each activity boundary, which can exceed
   a budget target because actions are atomic (see :doc:`budgets`).
   ``algorithm_energy_joules``, on evaluation rows only, is the energy the
   algorithm has used so far, excluding every pause of the algorithm clock
   for evaluation or checkpoint saving.
   This is a timing record, not an event trace: it never logs random
   draws, candidate lists, or message ordering.

``resource_metrics.csv``
   Process CPU/RSS/VMS and, where available, current-process CUDA and
   optional device-wide GPU fields, sampled at the same activity
   boundaries as ``timings.csv`` (no background monitoring thread). The
   first row has ``record_type=run_start``: it is sampled after the
   warmup and before the algorithm's models are built, and is the
   starting level for memory comparisons. On ``device: mps``,
   ``gpu_memory_reserved_bytes`` is the memory the Metal driver holds for
   the process, including PyTorch's cache.
   Maxima derived from this file are *maximum observed values at
   sampling boundaries*, not continuous peaks.

``agent_metrics.csv`` / ``global_metrics.csv``
   The **authoritative** scalar metric trajectories. Every scheduled
   evaluation checkpoint writes ``loss``, ``accuracy``,
   ``balanced_accuracy``, macro/weighted precision/recall/F1 for every
   evaluated model. ``agent_metrics.csv`` is keyed by
   (``checkpoint_id``, ``agent_id``); ``global_metrics.csv`` reduces
   across agents with an explicit ``aggregation`` (``centralized_model``,
   ``server_model``, ``agent_mean``, ``agent_weighted_mean``,
   ``agent_min``, ``agent_max``) and, for min/max, a ``source_agent_id``.
   Every row joins back to a ``timings.csv`` evaluation row via
   ``run_id`` + ``checkpoint_id``, and ``evaluated_at_utc`` always equals
   that row's ``finished_at_utc``.
   ``split`` is ``test``, ``validation`` (an agent's own partition), or, for
   agent-owned models, ``validation_pooled`` (every agent's validation data).

``own_accuracy.csv``
   Test accuracy on data like each agent's own, at every evaluation. It
   weights the model's accuracy on each class by the share of that class in
   the agent's training data. An agent's model has one row, for that agent. A
   model that all agents share (``server`` or ``centralized``) has one row per
   agent.

``model_distance.csv`` (algorithms with one model per agent only)
   One row per evaluation. ``relative_distance`` is the root mean square
   distance of the agents' models to their average, divided by the norm of
   that average. It covers trained weights only, and 0 means that every agent
   has the same model.

``computer_metrics.csv``
   One row per run: wall-clock duration, energy (CPU/GPU/RAM/total), and
   carbon-equivalent emissions, with a ``tracking_status``
   of ``completed``, ``disabled``, ``unavailable``, or ``failed`` (a
   tracker failure never fails the run itself). ``energy_source`` says how
   energy was obtained: ``apple_counters`` (hardware counters of an Apple
   silicon chip), or ``codecarbon:`` followed by the method CodeCarbon used
   for each part, such as ``CPU=cpu_load`` for an estimate. Emissions are
   ``energy_kwh * carbon_intensity_g_per_kwh / 1000``, in kg, with the
   intensity from the grid's ``runtime`` section. Without that field, the
   Swiss value for 2025, 90 g/kWh, is used. ``energy_kwh`` covers the whole run, including evaluation.
   ``algorithm_energy_kwh`` and ``algorithm_emissions_kgco2eq`` cover only
   the algorithm's own work, and are the ones to compare.

``confusion_matrices.csv``
   Sparse diagnostic snapshots -- one global-test matrix per unique
   *stored* checkpoint state and model owner (at most six per owner for
   communicating algorithms, four for ``local``/``centralized``), not a
   trajectory store. ``class_ids_json`` gives row/column class order;
   ``matrix_json`` has true classes as rows, predicted classes as
   columns.

``neighbors.csv`` (topology-using algorithms only)
   One ``change_type=initial`` row per agent, then a new row only when
   that agent's active neighbour set changes. Intentionally separate
   from ``coalitions.csv`` so an unchanged neighbour set is never
   recopied into a coalition record or vice versa.

Communication files (``run_seed{seed}/communication/``)
-------------------------------------------------------------

``model_sizes.csv``
   Raw byte size per logical payload ``type`` (the model architecture
   identifier, plus ``epsilon`` for CoL-family algorithms and ``degree``
   for CowL-family algorithms). Model size is the sum of
   ``parameter.numel() * parameter.element_size()`` over trainable
   tensors; no protocol/serialization overhead is simulated.

``messages.csv``
   One row per unidirectional logical payload transmission, with a
   deterministic monotonically increasing ``message_index`` (never
   ordered by physical ``sent_timestamp``). Joins to ``model_sizes.csv``
   on ``type`` to compute communication bytes. For ``local`` and
   ``centralized`` this file may contain only its header row. Supported
   ``topic`` values: ``initial_model_distribution``, ``client_update``,
   ``server_broadcast``, ``consensus_step_warmup``,
   ``semantic_bootstrap``, ``consensus_exchange``,
   ``degree_initial_exchange``, ``degree_refresh``.

Checkpoints and coalitions
-------------------------------

See :doc:`checkpoints` for ``checkpoints/checkpoint_manifest.csv`` and
the ``.pt`` parameter files, and the coalition algorithm pages
(:doc:`algorithms/sacoal_kappa` and siblings) together with
``coalition/coalitions.csv`` below for coalition-specific diagnostics.

``coalition/coalitions.csv`` (``sim_sacoal_*``/``dis_sacoal_*``/``sim_sacowal_*``/``dis_sacowal_*`` only)
   Records intra-/out-of-coalition neighbour sets
   (``intra_coalition_agents_json`` / ``out_coalition_agents_json``,
   with ``selection_rule`` = ``top_k`` or ``threshold`` and
   ``selection_parameter`` = the corresponding ``kappa``/``tau``). The
   full coalition is ``{agent_id} ∪ intra_coalition_agents_json``.
   Contains no neighbour-set column; the active neighbour set always
   comes from ``common/neighbors.csv``.

Output invariants
---------------------

- Every successful run has exactly one ``run_summary.csv`` row.
- Every agent has at least ten ``train`` samples in ``data_partition.csv``.
- Every scalar row in ``agent_metrics.csv``/``global_metrics.csv`` has a
  matching ``timings.csv`` row with ``record_type=evaluation`` and the
  same ``run_id`` + ``checkpoint_id``.
- No asynchronous row in ``timings.csv``, ``global_metrics.csv``, or
  ``confusion_matrices.csv`` carries a synthetic ``global_round``.
- Every transmitted degree value, including the initial CowL-family
  exchange, appears as one ``messages.csv`` row with ``type=degree``.
- For each topology-based run, ``neighbors.csv`` has one
  ``change_type=initial`` row per agent and later rows only on genuine
  change.
- Every ``resource_metrics.csv`` row after ``run_start`` corresponds to a ``timings.csv``
  activity boundary with matching run and activity coordinates.
- Every result table has the ``.csv`` extension and is uncompressed.
