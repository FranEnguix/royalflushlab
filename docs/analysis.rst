Analysis
===========

``rfl analyze`` reduces a project's ``output/`` tree into statistical
tables, LaTeX table sources, and plots. It never touches the queue,
runtime, or error directories.

.. code-block:: bash

   rfl analyze --project my_project --output-root output --analysis-seed 0

Comparison scope
--------------------

A comparison is valid only within a **comparison cell**: every factor
not intentionally varied is fixed (dataset and split policy,
distribution policy, agent count, run seeds, model, trainer/loss/
optimizer/batch/epoch policy, topology definition where applicable,
evaluation split/metric definitions, all four budgets). The algorithm
identifier and its own parameters are the intended variable.
A project can contain several topologies. Each one gets its own cell, named
after it (for example ``..__n010__complete``), and the topology-free algorithms
(``local``, ``centralized``, ``fedavg``, ``fedprox``) are repeated in every one
of them, because their results do not depend on it. Algorithms that ran on
different topologies are never in the same table.

The global-test split is never used to select a model, tune a
hyperparameter, or choose an experiment — only to report descriptively
after every configuration and budget is fixed.

Unit of analysis
---------------------

The independent statistical unit is **one run seed**. For decentralized
and local algorithms, a run-level value is obtained by first aggregating
across the agent models within that one run (``agent_mean`` for
local/DFL, ``server_model`` for fedavg/fedprox, ``centralized_model`` for
centralized), and only then aggregating across seeds. Agents are never
treated as independent repetitions.

``royalflushlab.analysis.aggregate.load_run_summary`` reduces one run
directory to every scalar a purely structural/diagnostic plot needs
(round duration, message composition, coalition evolution), always from
the ``last`` checkpoint. ``last`` is still written for run-completion
bookkeeping (see :doc:`checkpoints`), but **no comparison table or plot
ever reads it** (nor ``best``, which exists only as a labelled deployment
artifact): different algorithms reach ``last`` -- every applicable budget
crossed -- after wildly different total resource consumption, which makes
it an unfair basis for comparison. Every comparison instead uses
``royalflushlab.analysis.aggregate.load_budget_run_summary``, anchored to
a specific budget's reached checkpoint. Quality metrics (macro F1, balanced
accuracy, weighted F1, accuracy, loss, per-agent F1) are the scores of the
models at that checkpoint, as are cumulative/resource fields (message count,
bytes, wall/algorithm time, peak RAM/GPU). The mean of every evaluation up to
it is reported separately, as learning speed. Energy/CO2 cover the algorithm's
own work up to that checkpoint, without metric evaluation.

Statistics
--------------

``royalflushlab.analysis.statistics.summarize`` reports, per
configuration: ``n`` (successful runs), mean, sample standard deviation,
median, and a 95% percentile-bootstrap confidence interval
(``BOOTSTRAP_RESAMPLES = 10_000``, deterministic via
``numpy.random.default_rng(analysis_seed)``, applied to run-level values
only, never to agents or checkpoints). ``paired_differences`` computes
:math:`\Delta_s = M_{\text{candidate},s} - M_{\text{baseline},s}` for
experiments sharing run seeds.

Paired comparisons
---------------------

``rfl analyze --reference ALGORITHM`` (repeatable), or ``--selection``, compares
each reference with every other algorithm, seed by seed. For macro F1,
balanced accuracy, loss, and the agent measures below,
``by_budget/{budget}/paired/`` holds a LaTeX table
and a plot, plus one CSV with every number.

Each comparison is made on two measures:

- ``at_budget``: the test score when the budget was reached;
- ``interval_mean``: learning speed, the mean of every evaluation up to that
  point. It rewards fast early learning, but it also depends on how often an
  algorithm is evaluated and on work done before its next evaluation, such as
  the semantic bootstrap. Use ``at_budget`` for claims about final quality.

Three measures of the differences between agents are compared at the budget only:

- ``worst_agent_f1_macro``: macro F1 of the agent with the lowest score. For a
  server or centralized algorithm it is the score of its one model.
- ``agent_f1_macro_sd``: the standard deviation of macro F1 between agents.
- ``model_distance``: how far the agents' models are from their average, relative
  to its norm (``common/model_distance.csv``). Neither direction is better. It is
  missing from results recorded before that file existed.

Every comparison reports:

- the mean difference (reference minus other) with a 95% bootstrap CI, which
  is not adjusted for multiple comparisons;
- the matched-pairs rank-biserial correlation, an effect size from -1 to 1;
- the seeds won, tied, and lost by the reference;
- the exact two-sided Wilcoxon signed-rank p-value, and its Holm adjustment
  over every comparison in the same table (one cell, budget, metric, and measure).

Budgets, metrics, measures, and cells are not corrected for each other, so choose the
primary one before looking at the results. An exact test on ``n`` seeds cannot
give a p-value below ``2 / 2**n``. The table says so when that makes
significance impossible after the correction.

Planned comparisons
----------------------

``by_budget/{budget}/planned/`` tests the pairs of algorithms that answer the
study's questions: whether consensus weighted is better than consensus learning,
whether choosing partners helps, and what the initial training does alone
(``royalflushlab.analysis.planned``). It covers macro F1 and worst agent F1, with a
table and a plot per question and one CSV. The Holm correction is over the pairs
of one question. No option is needed.

For the ``training_examples`` budget, the same tests are repeated at 25% and 50%
of it. Each share uses the nearest evaluation, and is left out when none is
within 5% of the budget. ``progress/`` has the score and rank of every algorithm
at each share.

``partners/`` compares each coalition with the agent's other neighbors: the
distance is the total variation between the label shares of two agents'
training data, from 0 (the same) to 1 (no label in common). A coalition counts for
as long as the agent kept it. Algorithms that put every neighbor in the coalition
have nothing to compare.

Choosing a partner rule and tuning
-------------------------------------

``rfl select`` chooses one partner rule for SACoaL and SACowaL, and ``rfl tune`` the
learning rate and own parameters of every algorithm. Both use validation data
only. See :doc:`comparison_protocol`.

Trajectories
----------------

``royalflushlab.analysis.trajectories`` builds two kinds of aligned
trajectory, both filtered by an explicit ``split`` (validation/test data
must never be silently mixed):

- ``global_round_trajectory``: exact alignment by ``global_round`` for
  algorithms with a shared round.
- ``async_trajectory``: for asynchronous algorithms, defines a common
  grid on algorithm time, wall time, training steps, messages, or bytes
  and selects the **latest observed evaluation at or before** each grid
  coordinate, with no interpolation.

Each trajectory point reports ``n`` (contributing runs), mean, and
sample standard deviation; a plotted band is shown only when ``n >= 2``
at that point, and standard deviation is left empty (not zero) below
that. Round 1 (or the first grid point) always has ``n`` equal to the
full seed count; later points can have fewer contributing runs because
``algorithm_time_seconds`` is a real wall-clock budget and is not
deterministically replayable in round count across machines. A run
contributes to an ``async_trajectory`` grid point only while that
coordinate is within the run's own observed range (at or before its own
last recorded ``x_field`` value); once a run's own range ends, it drops
out of later grid points rather than forward-filling its last observed
value indefinitely -- outside a run's observed range, its contribution is
unavailable, never substituted.

Required tables
-------------------

``royalflushlab.analysis.tables`` produces six LaTeX tables per
comparison cell, per budget, per comparison group (see "Per-budget
comparison layout" below for where they live and why) -- never per-cell
alone, since every value in them is anchored to a specific budget's
reached checkpoint, never ``"last"`` (algorithm names escaped via
``royalflushlab.analysis.latex.escape``):

1. ``predictive_quality_table`` -- global-test macro F1, balanced
   accuracy, weighted F1, accuracy, and loss (mean ± SD, n) when
   the budget was reached.
2. ``learning_speed_table`` -- the mean of every evaluation up to the
   budget, for macro F1, balanced accuracy, and loss. It is not final
   quality.
3. ``agent_fairness_table`` -- mean-agent macro F1, worst-agent macro F1,
   agent SD, agent range (local/decentralized methods only; centralized
   and server models report ``not_applicable``).
4. ``communication_efficiency_table`` -- message count, raw bytes, model
   bytes, control bytes at the budget-reached checkpoint, and global-test
   macro F1.
5. ``runtime_sustainability_table`` -- wall time, algorithm time,
   instrumentation time, maximum observed RAM/CUDA memory at the
   budget-reached checkpoint (``training_time_seconds`` has no
   per-checkpoint snapshot in the artifacts and is reported
   ``not_applicable`` here), plus the algorithm's energy and CO2-equivalent
   emissions up to that checkpoint.
6. ``coalition_diagnostics_table`` -- coalition size and churn for
   coalition algorithms present in the cell, restricted to snapshots up
   to the budget-reached checkpoint (renders a placeholder note when the
   cell contains none).

Required plots
------------------

``royalflushlab.analysis.plots`` produces at least ten plot kinds
(macro F1/balanced accuracy vs. algorithm/wall time; vs. cumulative
bytes; reached-budget macro-F1/balanced-accuracy distribution; worst- vs.
mean-agent macro F1; time per round; message/byte composition by
channel; max observed RAM/CUDA by algorithm; energy/CO2 by algorithm;
confusion-matrix heatmaps and per-class F1; active-neighbour and
coalition-size evolution, as the mean across agents and then seeds, with
the neighbour plot written only when the topology changes during a run),
rendered with plotly. Every plot is written
twice: a static PNG (via kaleido, what the manifest lists and what other
tooling should read) and an interactive standalone HTML alongside it at
the same path.

``plot_round_duration`` (:func:`royalflushlab.analysis.trajectories.round_duration_trajectory`)
plots the real elapsed seconds spent completing each round, aligned by
round index, one line per algorithm. "Round" means a different unit of
work per algorithm family -- a synchronous algorithm's one shared
``global_round`` (``local``, ``centralized``, ``fedavg``, ``fedprox``,
``col``, ``cowl``) versus one agent's own asynchronous ``local_round``
(``acol``, ``acowl``, every coalition variant) -- so this compares each
algorithm's own round cost against itself across the run, not a claim
that round N is the same amount of work everywhere.
:attr:`royalflushlab.registries.algorithms.AlgorithmInfo.round_kind`
picks the matching ``timings.csv`` column per algorithm. For
``local_round`` algorithms, each agent's round counter advances
independently, so a duration is the elapsed-time delta between that
same agent's consecutive round completions, and different agents'
round N are pooled together at the same x -- the reported ``n`` at each
point therefore counts ``(run, agent)`` round instances, not just
contributing runs.

A by-budget trajectory/distribution plot for a given group is written
only when at least one algorithm in that group has the budget in
question as an applicable budget
(``royalflushlab.analysis.analyze_cmd._applicable_algorithms``).
Algorithms that never communicate (``local``, ``centralized``) are
excluded from the ``communication_bytes``/``message_count`` folders
entirely, rather than plotting a misleading constant-zero trace.

``plot_reached_budget_distribution`` renders one boxplot per
(metric, budget) pair -- macro F1 and balanced accuracy, each against
every one of the four budgets -- using only the runs that actually
reached that specific budget (see :doc:`budgets`, "Reached-budget
checkpoints"). A budget no run in the cell ever reached (e.g.
``communication_bytes`` in an all-non-communicating cell) is skipped
rather than rendered empty, matching the same convention.

Class labels (from ``classes.csv``, capitalized -- first letter upper,
rest lower, e.g. ``SEKER`` displays as ``Seker`` -- not left all-caps),
human-readable algorithm names
(``royalflushlab.registries.algorithms.display_name_for_algorithm``,
e.g. ``Sim-SACoaL-κ`` rather than ``sim_sacoal_kappa``), and agent/model-owner ids
rendered as a Unicode subscript
(``royalflushlab.topology.naming.subscript_label_for_owner``, e.g.
``a₁`` rather than ``a1``; ``server``/``centralized`` capitalized) are
used wherever a plot or table would otherwise show a raw class ID,
registry key, or internal agent identifier.

Confusion-matrix heatmaps (``plot_confusion_matrix_heatmap``) and
per-class F1 are anchored to the ``training_examples`` budget-reached
checkpoint (a single, consistent choice across every algorithm, rather
than each one's own idiosyncratic ``"last"`` stopping point). They
annotate every cell with its raw count directly on the plot (no need to
read color intensity off the scale), and their filename/title both
include the checkpoint id the matrix was computed from
(``{cell}__{algorithm}__checkpoint_{checkpoint_id}__confusion_matrix.png``),
so a given matrix can always be traced back to the exact checkpoint that
produced it.

Message/byte composition is bucketed into exactly three channels
regardless of the underlying topic diversity: ``epsilon`` (CoL-family
control messages), ``degree`` (CowL-family control messages), and
"model exchange" (every topic that carries the model parameters
themselves -- consensus exchange, server broadcast, client update,
initial model distribution, semantic bootstrap, ...). This keeps the
plot readable regardless of how many distinct topics an algorithm uses.
A separate log-scale panel shows the ``epsilon`` and ``degree`` message
counts alone, because degrees are exchanged only once per run and their
segment is otherwise too thin to see. Counts are totals across run seeds.

Studies and cross-distribution summaries
---------------------------------------------

A **comparison cell** fixes ``data_distribution`` as one of its key
fields (two Dirichlet ``alpha`` values are different cells, never
pooled), and has at most one topology. A **study**
(``royalflushlab.analysis.comparison_cell.study_key``/
``group_by_study``) is a group of cells sharing every other cell
dimension -- the set of cells one would naturally want to view *side by
side* to see how an algorithm degrades under heterogeneity. Studies are
used only for presentation: every seed-level aggregation still happens
entirely within its own cell, and distributions are never averaged
together, only placed in adjacent subplot panels or table columns.
Distributions are ordered from least to most heterogeneous
(``royalflushlab.analysis.comparison_cell.heterogeneity_sort_key``):
IID first, then Dirichlet by descending ``alpha``.

Per-budget comparison layout
---------------------------------

Every cell also records, per run, the checkpoint at which each of the
four budgets was first reached (see :doc:`budgets`, "Reached-budget
checkpoints"). ``royalflushlab.analysis.trajectories.budget_reached_x_values``
turns this into a per-run cutoff, and
``royalflushlab.analysis.trajectories.async_trajectory``'s
``cutoff_by_run`` parameter restricts a trajectory to only the data
recorded from the start of the run up to that cutoff -- runs that never
reached the budget are excluded outright, never treated as cutoff-at-zero
-- so that plots under one budget's folder are a fair comparison of
"what had each algorithm achieved by the time it reached this budget",
never a whole run's eventual best.

For each of the four budgets, ``{analysis_output}/by_budget/{budget}/``
contains one subfolder per comparison group
(``royalflushlab.analysis.analyze_cmd.BUDGET_GROUPS``), each written
only when at least two of its members are present in the cell (or at
least one, for ``global``) and the budget is applicable to at least one
of them. Every group folder holds that group's 6 required tables (see
"Required tables" above) and its ``plot_worst_vs_mean_agent`` fairness
plot, both built from budget-anchored summaries, plus:

- ``global`` -- every algorithm present in the cell.
- ``col_family`` / ``cowl_family`` -- one DFL family plus the ``fedavg``
  baseline (``ALGORITHM_FAMILIES["col_family_with_baseline"]`` /
  ``["cowl_family_with_baseline"]``).
- ``col_vs_cowl`` -- both DFL families together, no baselines, for
  comparing epsilon-consensus (CoL) against Metropolis-Hastings-weighted
  consensus (CowL) directly.
- ``baselines`` -- ``local``, ``centralized``, ``fedavg``, ``fedprox``
  (``ALGORITHM_FAMILIES["baselines_all"]``).
- ``co2eq`` -- energy (J) and CO2eq (mg) of the algorithm's own work until
  each run reached this budget, one panel each, as mean ± SD across seeds
  (see ``royalflushlab.analysis.energy_plots.plot_energy_and_emissions``).
  Metric evaluation is excluded, as it is from ``algorithm_time_seconds``.
  Results recorded without ``algorithm_energy_joules`` show no energy. If a
  cell's runs obtained energy in different ways, or used different carbon
  intensities, ``analyze`` prints a warning and leaves the affected values out
  of the plot and the table.
- ``resources`` -- CPU/RAM/GPU usage up to the moment each run reached
  this budget, converting the budget's cutoff into an equivalent
  ``algorithm_elapsed_seconds`` value (the column ``resource_metrics.csv``
  actually has) via
  ``budget_reached_x_values(..., x_field="algorithm_elapsed_seconds")``.
  One panel shows CPU time spent on algorithm work (seconds, mean ± SD
  across seeds); the other shows peak RAM above the run's starting
  level and peak GPU memory allocated, both in MB (each run's peak, then
  mean ± SD across seeds). The starting level is the ``run_start`` sample;
  results recorded without it show no RAM bars. The GPU trace is included
  only when at least one algorithm has a real, non-null value, since a ``device: cpu`` study has every GPU
  field hard-``None`` by construction, and a flat all-zero bar would
  carry no information.

The ``resources`` folder also holds ``gpu_usage`` for GPU runs: GPU
utilization (%) in one panel, and peak allocated and reserved GPU memory (MB)
in the other, all as mean ± SD across seeds. Utilization is device-wide (see :doc:`limitations`). Results
recorded before utilization was sampled show only the memory panel, and a
``device: cpu`` study writes no GPU plot. ``device: mps`` runs never have
utilization, so they show only memory.

When a project has several topologies or several numbers of agents,
``by_budget/{budget}/network/`` shows how each algorithm changes with them, for
one dataset and distribution at a time
(``royalflushlab.analysis.network_effects``):

- ``{metric}_by_topology``: the same algorithm and number of agents on each
  topology, compared with the sparsest one (ring, small world, custom,
  complete).
- ``{metric}_by_agents``: the same algorithm and topology with each number of
  agents, compared with the smallest. The dataset does not grow, so more agents
  also means less data for each of them.

Each has a plot and a table of differences paired by seed, with an exact Wilcoxon
test, Holm-adjusted over the table, and the data sent on both networks. One CSV
per dataset and distribution has every number. ``centralized`` is left out of the
tests, because no network changes it. With ``--selection``, only the variants
with the chosen partner rule are included.

A denser topology sends much more data for the same training, so its score alone
does not show that it is a better choice: read it next to the data sent, or use
the ``communication_bytes`` budget.

Within each group folder, a ``summary/`` subfolder holds the
cross-distribution views for that group's study, each spanning every
distribution the study sweeps:

1. Learning curves: one panel per distribution (ordered
   least-to-most-heterogeneous), every panel plotting the same
   algorithms with identical colors and a shared y-axis
   (``plot_learning_curves_by_distribution``).
2. Robustness-to-heterogeneity: one line per algorithm, x-axis ordered
   IID → lowest Dirichlet alpha, mean ± 95% bootstrap CI across seeds at
   each distribution (``plot_robustness_to_heterogeneity``).
3. Final-results: a grouped point plot
   (``plot_final_results_grouped``) and its LaTeX counterpart
   (``royalflushlab.analysis.tables.final_results_table``), rows are
   algorithms, columns are distributions ordered the same way plus a
   performance-drop-from-IID column, mean ± CI across seeds. A
   distribution entirely missing for one algorithm renders
   ``not_applicable`` rather than a fabricated value.

Each coalition algorithm (``sacoal_kappa``, ``sacoal_tau``,
``sacowal_kappa``, ``sacowal_tau``) is registered twice under an
orientation parameter ``eta`` -- ``sim_*`` prioritizes the most compatible
neighbors, ``dis_*`` the least compatible. ``ALGORITHM_FAMILIES`` also
includes four ``sim_vs_dis_*`` pairs (one per coalition algorithm, holding
the mixing mechanism and selection rule fixed and varying only ``eta``)
plus a combined ``sim_vs_dis`` family across all eight, though these are
not part of the by-budget layout above (which only groups by mixing
mechanism, not orientation).

Output
----------

``royalflushlab.analysis.analyze_cmd.run_analyze`` orchestrates
scan → group into studies (and, within each study, comparison cells) →
per-cell, non-comparison diagnostic plots (``{analysis_output}/plots/``)
→ per-cell, per-budget, per-group tables and plots
(``{analysis_output}/by_budget/{budget}/{group}/``) → per-study,
per-budget, per-group cross-distribution summaries
(``.../by_budget/{budget}/{group}/summary/``) → manifest. Every produced
table and plot file is listed in the manifest so results can be traced
back to their generating cell.

The by-budget/by-group/by-metric layout writes far more plots per
project than a single flat comparison would; ``run_analyze`` opens one
``kaleido.start_sync_server()`` for the whole command (closed in a
``finally`` block) so every ``write_image()`` call reuses the same
headless-Chrome instance rather than plotly/kaleido's default of
launching and tearing one down per call, which otherwise dominates
runtime once plot counts run into the hundreds.
