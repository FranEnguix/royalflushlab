Comparing algorithms fairly
===========================

This page describes a study that chooses one partner rule, tunes every
algorithm with the same effort, and only then compares them. Repeat it for each
dataset. No step before the last one reads a test metric.

.. list-table::
   :header-rows: 1

   * - Step
     - Seeds
     - Data used to decide
     - Command
   * - 1. Choose one partner rule for SACoaL and SACowaL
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
     - {source: generated, seed_policy: per_run, name: small_world, k: 4, p: 0.2, seed: 42}
     - {source: generated, seed_policy: fixed, name: complete}

With ``seed_policy: per_run``, each run seed has its own small world network, which
every algorithm shares. Comparisons stay paired by seed, and the conclusions are
about small world networks with these settings instead of one drawing. A single
drawing can be unusual: with 20 agents and seed 42, it is less clustered than a
random network with as many connections. With only 10 agents, small world and random
networks are hard to tell apart, so describe that one as sparse.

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

How long to train
--------------------

Fix the number of passes before the final runs, and use the same number for every
algorithm. The template uses 150. Curves do not have to be flat for a conclusion
at that budget: "after 150 passes, A scores higher than B" needs only the same
budget and enough seeds. A claim about final quality does need them to be flat.

``by_budget/training_examples/progress/`` shows the score and rank of every
algorithm at 25%, 50%, and 100% of the budget. If the ranking is the same at all
three, the conclusion does not depend on where training stopped. If it changes,
report that too. The curves of ``f1_macro`` against the budget show whether an
algorithm was still improving.

Values for the other budgets
------------------------------

A run stops only when it has reached every budget, so a value that is too high
makes every run longer. Set data sent, messages, and algorithm time low enough
that every algorithm reaches them before its last pass. All comparisons then come
from the same runs.

The values below are 90% of the least that any algorithm uses in 150 passes,
rounded down. They were chosen from short runs, without looking at scores:

.. list-table::
   :header-rows: 1

   * - Dataset and model
     - ``communication_bytes``
     - ``message_count``
     - ``algorithm_time_seconds``
   * - ``dry_bean``, ``mlp64_32``, batch size 16
     - 36 MB
     - 2,700
     - 26
   * - ``fashion_mnist``, ``cnn_small``, batch size 32
     - 410 MB
     - 2,700
     - 260
   * - ``cifar10``, ``resnet8_gn``, batch size 32
     - 840 MB
     - 2,700
     - 410

- ``fedavg`` with 10 agents sends the least, so it sets data sent and messages.
  ``centralized`` is the fastest, so it sets the time. ``local`` and
  ``centralized`` send nothing and do not take part in the first two.
- The times were measured on an Apple M4 Max, on the CPU for ``dry_bean`` and on
  the GPU for the others, one experiment at a time. Measure them again on other
  hardware.
- Measure all of them again after changing the model, batch size, number of
  passes, or smallest number of agents.
- Decentralized algorithms reach the data budget early, for example ``col`` at
  about pass 22 with 10 agents on a small world network and pass 2 with 20 agents
  on a complete one. That budget mainly compares them with ``fedavg`` and
  ``fedprox``. With matched consensus iterations, decentralized algorithms already
  send similar amounts of data in 150 passes.

``rfl init --dataset NAME`` writes the grid of the final comparison with these
values. Its learning rates, ``mu``, and partner rule are placeholders until steps 1
and 2 are done.

Questions and planned comparisons
------------------------------------

Three pairs of algorithms differ only in how models are combined, and the rows
differ in how partners are chosen:

.. list-table::
   :header-rows: 1

   * - Partners
     - Consensus learning
     - Consensus weighted
   * - All neighbors
     - ``col``
     - ``cowl``
   * - One random neighbor
     - ``acol``
     - ``acowl``
   * - Chosen by model similarity
     - ``*_sacoal_*``
     - ``*_sacowal_*``

``rfl analyze`` always tests these pairs when both algorithms were run, in
``by_budget/{budget}/planned/``. Each question has its own Holm correction:

- ``consensus_rule``: ``cowl`` against ``col``, ``acowl`` against ``acol``, and
  SACowaL against SACoaL with the same partner rule.
- ``partner_choice``: SACoaL, SACowaL, and SWANS against the asynchronous
  algorithm of their family, which draws partners at random.

SACoaL and SACowaL train once and exchange models before their first round. That
step is part of the algorithm, and its training and messages count toward every
budget, so the comparison with ``acol`` and ``acowl`` is fair. ``by_budget/training_examples/partners/`` shows whether the chosen partners
have more similar labels than the other neighbors.

Groups of similar agents
---------------------------

Under Dirichlet skew, an agent may have no neighbor with similar data. This split
gives several agents a similar label mix, as in hospitals with similar patients:

.. code-block:: yaml

   data_distribution: {name: groups, num_groups: 2, majority_share: 0.9}

It suits algorithms that choose partners by similarity, so report it apart from
IID and Dirichlet, and do not use it to choose the partner rule. ``rfl analyze``
treats it as a separate study.

Step 1: choose a partner rule
--------------------------------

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

``rfl select --project NAME`` chooses one partner rule per dataset: Sim or Dis,
``kappa`` or ``tau``, and its value. SACoaL and SACowaL both use it from then on.
If each family had its own best rule, a difference between them could come from the
partner rule instead of the way models are combined. The command says how much
better each family would do with its own best rule.

The entries of both algorithms are written to
``selection/{dataset}__{model}__selected_algorithms.yml``. The score is macro F1
on validation data when the budget was reached, averaged over seeds and then over
the two families, data distributions, topologies, and numbers of agents. The best
rule can depend on the number of neighbors, so choose it on every topology of the final
comparison, not on one.

``consensus_iterations`` and ``consensus_step_warmup_iterations`` set the amount
of communication. They are not part of what is chosen, and the file with the
chosen algorithms leaves them out: copy the expressions from the grid.

Agent models are scored on every agent's validation data together
(``split = validation_pooled``). Under label skew, an agent's own validation data
rewards a model that fits only that agent's labels.

Step 2: tune every algorithm
-------------------------------

Every algorithm tries the same learning rates. An algorithm with a parameter of
its own, such as ``fedprox`` or ``swans``, also tries that. Put ``lr`` next to the name, not
under ``training``:

.. code-block:: yaml

   algorithm:
     - {name: local, lr: [0.0003, 0.001, 0.003, 0.01, 0.03]}
     - {name: fedavg, lr: [0.0003, 0.001, 0.003, 0.01, 0.03]}
     - name: fedprox
       lr: [0.0003, 0.001, 0.003, 0.01, 0.03]
       params: {mu: [0.01, 0.1, 1.0]}
     - name: swans
       lr: [0.0003, 0.001, 0.003, 0.01, 0.03]
       params:
         consensus_iterations: "3 * num_edges // num_agents"
         consensus_step_warmup_iterations: "num_agents * 5"
         distance_sensitivity: [10, 30, 100]
         minimum_exchange_probability: 0.0
     # ... the other algorithms, SACoaL and SACowaL with the rule chosen in
     # step 1

``rfl tune --project NAME`` refuses a project where the algorithms tried
different learning rates. It warns when the best one is at the end of the list,
because a better one may lie beyond it: extend the list for every algorithm and
run the new values.

Do not tune ``consensus_iterations``. It sets the amount of communication, which
the comparison keeps equal.

Step 3: compare
-----------------

Write one grid per dataset with ``rfl init --dataset NAME --output NAME.yml``, and
replace its algorithms with the entries of
``tuning/{dataset}__{model}__tuned_algorithms.yml``. The grids can share a project name. Then run:

.. code-block:: bash

   rfl analyze --project FINAL \
     --selection selection/selection.json --tuning tuning/tuning.json

It stops if a seed was already used for choosing, if SACoaL or SACowaL was not run
with the chosen partner rule, or if an algorithm was not run as tuned. SACoaL and SACowaL
with the chosen rule are the references of the paired comparisons (see
:doc:`analysis`). Add ``--reference swans`` to compare SWANS with every algorithm.

Decide which budget, metric, and measure is the main result before looking at the
results. The score when the ``training_examples`` budget was reached is the usual
choice.
