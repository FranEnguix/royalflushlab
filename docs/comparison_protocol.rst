Comparing algorithms fairly
===========================

This page describes a study that chooses one coalition variant, tunes every
algorithm with the same effort, and only then compares them. Repeat it for each
dataset. No step before the last one reads a test metric.

.. list-table::
   :header-rows: 1

   * - Step
     - Seeds
     - Data used to decide
     - Command
   * - 1. Choose one SACoaL or SACowaL variant
     - Choosing seeds, for example 1001 to 1005
     - Validation
     - ``rfl select``
   * - 2. Tune every algorithm
     - The same choosing seeds
     - Validation
     - ``rfl tune``
   * - 3. Final comparison
     - At least 10 new seeds
     - Test
     - ``rfl analyze``

Conditions to compare
------------------------

An algorithm can win on one network and lose on another, so run the final
comparison on several:

.. list-table::
   :header-rows: 1

   * - Factor
     - Values
     - What it shows
   * - Data distribution
     - IID, Dirichlet 0.5, Dirichlet 0.1
     - The cost of label skew. With IID data the agents' models should be alike,
       so a gain from choosing partners that is as large there has another cause.
   * - Topology
     - Small world, complete
     - The effect of having few or many neighbors. Coalition algorithms have the
       most partners to choose from on a complete network.
   * - Number of agents
     - For example 10 and 20
     - The effect of more agents, each with less data

.. code-block:: yaml

   data_distribution:
     - name: iid
     - {name: dirichlet, alpha: [0.5, 0.1]}
   num_agents: [10, 20]
   topology:
     - {source: generated, seed_policy: fixed, name: small_world, k: 4, p: 0.2, seed: 42}
     - {source: generated, seed_policy: fixed, name: complete}

On a complete network, one iteration of ``cowl`` gives every agent the average of
all models, much like ``fedavg`` without a server.

``rfl analyze`` compares the algorithms on each topology separately, and then
each algorithm across topologies and numbers of agents (see :doc:`analysis`).

Same training and same communication
--------------------------------------

Give the training budget as ``training_passes`` (see :doc:`budgets`), so that
algorithms that work in whole rounds stop exactly on it.

One iteration of ``col`` or ``cowl`` sends a model over every connection, but one
iteration of an asynchronous algorithm uses a single connection. With equal
``consensus_iterations``, the synchronous algorithms therefore communicate more,
and part of any difference in quality comes from that. Both send the same number
of models per local training when

.. math::

   H_{\text{async}} = H_{\text{sync}} \cdot \frac{\text{num\_edges}}{\text{num\_agents}}

In a grid, write the asynchronous value as an expression, for example
``"3 * num_edges // num_agents"`` for 3 synchronous iterations. ``rfl expand``
warns when the values in a grid are not matched.

``fedavg`` and ``fedprox`` send two models per agent and round, which
decentralized algorithms cannot match. For them, report quality next to the data
sent. ``by_budget/training_examples/{group}/`` has a plot for this, ending in
``f1_macro_vs_bytes_sent``.

Step 1: choose a variant
---------------------------

Run the eight variants with the values of ``kappa`` and ``tau`` to try, and the
same learning rate for all of them:

.. code-block:: yaml

   algorithm:
     - name: sim_sacoal_kappa
       params:
         consensus_iterations: "3 * num_edges // num_agents"
         consensus_step_warmup_iterations: "num_agents * 5"
         bootstrap_epochs: 1
         similarity_function: cosine
         intra_coalition_probability: 0.8
         kappa: [0.3, 0.5, 0.7]
     # ... the other seven variants, with three values each

``rfl select --project NAME`` chooses one winner per dataset, and writes its
entry to ``selection/{dataset}__{model}__selected_algorithm.yml``. The score is
macro F1 on validation data when the budget was reached, averaged over seeds and
then over data distributions, topologies, and numbers of agents. The best variant
can depend on the number of neighbors, so choose it on every topology of the final
comparison, not on one.

``consensus_iterations`` and ``consensus_step_warmup_iterations`` differ between
networks when they are matched as above. They are not part of what is chosen, and
the file with the chosen algorithm leaves them out in that case: copy the
expressions from the grid.

Agent models are scored on every agent's validation data together
(``split = validation_pooled``). Under label skew, an agent's own validation data
rewards a model that fits only that agent's labels.

Step 2: tune every algorithm
-------------------------------

Every algorithm tries the same learning rates. An algorithm with a parameter of
its own, such as ``fedprox``, also tries that. Put ``lr`` next to the name, not
under ``training``:

.. code-block:: yaml

   algorithm:
     - {name: local, lr: [0.0003, 0.001, 0.003, 0.01, 0.03]}
     - {name: fedavg, lr: [0.0003, 0.001, 0.003, 0.01, 0.03]}
     - name: fedprox
       lr: [0.0003, 0.001, 0.003, 0.01, 0.03]
       params: {mu: [0.01, 0.1, 1.0]}
     # ... the other algorithms, and the variant chosen in step 1

``rfl tune --project NAME`` refuses a project where the algorithms tried
different learning rates. It warns when the best one is at the end of the list,
because a better one may lie beyond it: extend the list for every algorithm and
run the new values.

Do not tune ``consensus_iterations``. It sets the amount of communication, which
the comparison keeps equal.

Step 3: compare
-----------------

Copy the entries of ``tuning/{dataset}__{model}__tuned_algorithms.yml`` into the
final grid, one grid per dataset. The grids can share a project name. Then run:

.. code-block:: bash

   rfl analyze --project FINAL \
     --selection selection/selection.json --tuning tuning/tuning.json

It stops if a seed was already used for choosing, if the chosen variant has other
parameters, or if an algorithm was not run as tuned. The chosen variant is the
reference of the paired comparisons (see :doc:`analysis`).

Decide which budget, metric, and measure is the main result before looking at the
results. The score when the ``training_examples`` budget was reached is the usual
choice.
