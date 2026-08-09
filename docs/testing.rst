Testing
==========

Layout
----------

.. code-block:: text

   tests/
   ├── unit/            # one subpackage per src/royalflushlab package
   │   ├── algorithms/
   │   ├── analysis/
   │   ├── artifacts/
   │   ├── budgets/
   │   ├── config/
   │   ├── data/
   │   ├── evaluation/
   │   ├── models/
   │   ├── randomness/
   │   ├── registries/
   │   ├── scheduler/
   │   ├── topology/
   │   └── training/
   ├── integration/     # multi-module flows: queue lifecycle, analyze CLI
   └── e2e/              # full CLI invocations

Run the full suite with:

.. code-block:: bash

   pytest -q

Every ``tests/`` package includes an ``__init__.py`` so pytest's
rootdir-relative import naming does not collide when two subpackages
happen to define a same-named test module (for example
``test_build.py`` existing under both ``unit/models`` and
``unit/topology``).

Hermetic by construction
-----------------------------

No test requires network access. Dataset loaders expose a seam
(``data/loader.py``) that tests monkeypatch to supply small in-memory
tensors instead of downloading real data (Dry Bean, MNIST, Fashion-MNIST,
CIFAR-10). ``tests/unit/analysis/_helpers.py`` builds a real, hermetic
``output/`` tree by calling
``royalflushlab.artifacts.run_executor.execute_run(...,
enable_carbon_tracking=False)`` directly, bypassing the queue lifecycle
for speed while still exercising the genuine artifact-writing code path.
Carbon tracking is disabled in every test call site (it adds ~11s of
overhead per run and provides no additional coverage over the dedicated
``computer_metrics`` unit tests) but defaults to enabled for real runs.

Determinism as a test property
------------------------------------

Because every run is fully determined by its run seed
(:doc:`determinism`), most correctness properties are checked by
running the same experiment twice with the same seed and asserting
byte-identical or value-identical artifacts, and by running with two
different seeds and asserting the results differ. RNG substream tests
specifically guard against the reuse bug class where a substream
constructor is called fresh on every draw instead of once and reused:
this resets the underlying ``SeedSequence`` and silently replays the
same first value forever.

Integration and end-to-end coverage
------------------------------------------

``tests/integration/test_queue_lifecycle.py`` drives ``run``/``start``
through the real queue → runtime → output/error directory lifecycle,
including a simulated mid-run failure to check the error-directory
invariant (no partially-successful experiment ever appears below
``output/``).

``tests/integration/test_analyze.py`` runs a small multi-algorithm,
multi-seed hermetic project through the real ``analyze`` CLI end to end
and verifies every produced plot file is a genuinely readable image
(``PIL.Image.open(...).verify()``), not just a non-empty file.

``tests/e2e`` exercises the console-script entry points
(``royalflushlab``/``rfl``) as external processes.

Quality gates
-----------------

.. code-block:: bash

   ruff format --check .
   ruff check .
   mypy src tests
   pytest -q
   python -m sphinx -W -b html docs docs/_build/html

``mypy`` applies full strict settings to ``src/``; a ``tests.*`` override
relaxes ``disallow_untyped_defs``/``disallow_incomplete_defs`` since test
functions do not need annotated return types, but production code has no
such relaxation.
