Quickstart
==========

This walks through a complete, small experiment from an empty directory to
statistical tables and plots. Every command below is executed verbatim
during the project's final verification (see :doc:`testing`), so it is
guaranteed to work exactly as written against a matching Royal Flush Lab
checkout.

1. Create a working directory and initialize a grid template
--------------------------------------------------------------

.. code-block:: bash

   mkdir my_study && cd my_study
   rfl init

This writes ``experiment_grid.yml``, the authoritative grid template, to
the current directory. Edit it to describe your comparison (see
:doc:`configuration`).

2. (Optional) Generate a topology ahead of time
-------------------------------------------------

.. code-block:: bash

   rfl gen-graph --topology ring --num-agents 10 --seed 42 --output graphs

Writes ``ring__n010.gml``, ``.pdf``, and ``.html`` under ``graphs/``. This
step is optional: ``rfl run`` generates (or reuses) any needed topology
automatically from the grid's ``topology`` block.

3. Expand the grid into concrete experiments
-----------------------------------------------

.. code-block:: bash

   rfl expand --grid experiment_grid.yml

Validates every combination and writes one concrete, immutable YAML file
per combination to ``queue/``. Expansion is transactional by default: an
invalid combination leaves ``queue/`` untouched. Use ``--skip-invalid`` to
write only the valid combinations and print every skipped one.

4. Run the queue
------------------

.. code-block:: bash

   rfl run --queue queue

Processes every file in ``queue/`` in filename order. Each experiment is
copied into ``runtime/{experiment_uuid7}/``, run for every configured seed,
and then moved to ``output/{project}/{algorithm}/{dataset}/n{agents:03d}/{experiment_uuid7}/``
on success, or to ``error/{experiment_uuid7}/`` on failure (with
``failure.json`` recording the cause).

``rfl start --grid experiment_grid.yml`` is a convenience command that
performs steps 3 and 4 together.

5. Analyze the results
-------------------------

.. code-block:: bash

   rfl analyze --project <project_name> --analysis-seed 123

``<project_name>`` is the ``project.name`` field from your grid (the
authoritative template uses ``thesis_baselines``). Writes LaTeX tables,
plots, and a machine-readable ``analysis_manifest.json`` under
``analysis/`` by default (``--analysis-output`` to change this).

Statistics (mean, sample standard deviation, median, and a 95%
percentile-bootstrap confidence interval over 10,000 resamples) are
deterministic given ``--analysis-seed``.

What you get
--------------

- ``analysis/tables/*.tex``: predictive quality, agent fairness,
  communication efficiency, runtime/sustainability, and coalition
  diagnostics tables, one set per comparison cell.
- ``analysis/plots/*.png``: quality-vs-time/bytes curves with
  mean +/- sample-SD bands, final-metric distributions, worst-vs-mean-agent
  fairness scatter, communication composition, resource/energy/emissions
  bar charts, and (where applicable) confusion-matrix heatmaps and
  coalition-size evolution.
- ``analysis/analysis_manifest.json``: every table/plot path plus the
  comparison cells that were compared.
