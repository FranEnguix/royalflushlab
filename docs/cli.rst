CLI reference
=============

Royal Flush Lab exposes two identical console scripts: ``royalflushlab``
and ``rfl`` (a shorter alias). Every example below uses ``rfl``.

``rfl --version``
------------------

Prints the installed package version and exits.

``rfl init``
------------

.. code-block:: text

   rfl init [--output PATH] [--dataset NAME] [--force]

Writes the authoritative experiment grid YAML template to ``PATH``
(default ``experiment_grid.yml`` in the current directory). Refuses to
overwrite an existing file unless ``--force`` is given.

``--dataset`` writes the grid of the final comparison on ``dry_bean``,
``fashion_mnist``, or ``cifar10`` instead, with the budgets for that dataset (see
:doc:`comparison_protocol`).

``rfl expand``
---------------

.. code-block:: text

   rfl expand --grid GRID_YAML [--queue PATH] [--skip-invalid]

Expands a grid YAML file into concrete experiment YAML files under
``--queue`` (default ``queue/``). By default, expansion is transactional:
if any resolved combination is invalid, nothing is written and every
invalid combination is reported. ``--skip-invalid`` writes the valid
combinations and reports every skipped one instead of failing.

``rfl run``
-----------

.. code-block:: text

   rfl run [--queue PATH] [--runtime PATH] [--output PATH] [--error PATH]
            [--graphs PATH] [--stop-on-failure]

Processes every ``*.yml`` file in ``--queue`` (default ``queue/``) in
filename order. Each experiment runs in ``--runtime`` (default
``runtime/``), then moves to ``--output`` (default ``output/``) on success
or ``--error`` (default ``error/``) on failure. Generated topologies are
looked up in / written to ``--graphs`` (default ``graphs/``).
``--stop-on-failure`` halts the queue after the first failed experiment
instead of continuing to the next one.

Each run seed executes in its own new process, one at a time, so memory and
CPU measurements do not depend on what ran before. A short warmup on a
throwaway model comes before the measurements and does not change results.

``rfl start``
-------------

.. code-block:: text

   rfl start --grid GRID_YAML [--queue PATH] [--runtime PATH] [--output PATH]
              [--error PATH] [--graphs PATH] [--skip-invalid] [--stop-on-failure]

Convenience command: runs ``expand`` followed by ``run`` with the same
options.

``rfl gen-graph``
-----------------

.. code-block:: text

   rfl gen-graph --topology {complete,ring,small_world} --num-agents N
                  --output DIR [--seed SEED] [--k K] [--p P]

Generates a topology graph and writes ``{basename}.gml``,
``{basename}.pdf``, and ``{basename}.html`` under ``DIR``. Examples:

.. code-block:: bash

   rfl gen-graph --topology ring --num-agents 10 --seed 42 --output graphs
   rfl gen-graph --topology complete --num-agents 10 --output graphs
   rfl gen-graph --topology small_world --num-agents 10 --seed 42 --k 4 --p 0.2 --output graphs

``--k``/``--p`` are only valid (and required) for ``small_world``. An
existing GML file at the documented filename is reused only when it
exactly matches the requested definition; otherwise generation fails
rather than silently overwriting it.

``rfl analyze``
----------------

.. code-block:: text

   rfl analyze --project NAME [--output-root PATH] [--analysis-seed SEED]
                [--analysis-output PATH] [--selection PATH] [--tuning PATH]
                [--reference ALGORITHM]...

Scans successful experiments for project ``NAME`` under ``--output-root``
(default ``output/``), groups them into comparison cells, and writes
LaTeX tables and plots plus ``analysis_manifest.json`` under
``--analysis-output`` (default ``analysis/``). ``--analysis-seed``
(default ``123``) seeds the deterministic bootstrap resampling.
``--reference`` adds paired comparisons between that algorithm and every other
one. ``--selection`` takes the ``selection.json`` written by ``rfl select`` and
uses SACoaL and SACowaL with the chosen partner rule as references. ``--tuning`` takes the ``tuning.json``
written by ``rfl tune`` and requires every algorithm to be run as tuned (see
:doc:`comparison_protocol`).

``rfl select``
---------------

.. code-block:: text

   rfl select --project NAME [--output-root PATH] [--budget BUDGET]
               [--selection-output PATH] [--force]

Chooses one of the SACoaL and SACowaL variants, for each dataset, from validation
results at ``--budget`` (default ``training_examples``). Writes ``selection.json``,
and for each dataset the chosen grid entry and a ranking table, under
``--selection-output`` (default ``selection/``). An existing selection is kept
unless ``--force`` is given.

``rfl tune``
-------------

.. code-block:: text

   rfl tune --project NAME [--output-root PATH] [--budget BUDGET]
             [--tuning-output PATH] [--force]

Chooses the learning rate and own parameters of every algorithm, for each
dataset, from validation results. Every algorithm must have tried the same
learning rates. Writes ``tuning.json``, and for each dataset the tuned grid
entries and a ranking table, under ``--tuning-output`` (default ``tuning/``).
