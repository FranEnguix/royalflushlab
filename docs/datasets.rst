Dataset formation and partitioning
===================================

Registered datasets
-----------------------

.. list-table::
   :header-rows: 1

   * - Internal identifier
     - Display name
     - Kind
     - Compatible model families
   * - ``dry_bean``
     - Dry Bean
     - tabular
     - ``mlp``
   * - ``mnist``
     - MNIST
     - image
     - ``mlp``, ``cnn``, ``mobilenet``, ``resnet``
   * - ``fashion_mnist``
     - FashionMNIST
     - image
     - ``mlp``, ``cnn``, ``mobilenet``, ``resnet``
   * - ``cifar10``
     - CIFAR-10
     - image
     - ``mlp``, ``cnn``, ``mobilenet``, ``resnet``

Train/test split
--------------------

The untouched **global test set** is always separated first, before any
agent partitioning:

- **Datasets with an official split** (MNIST, FashionMNIST, CIFAR-10): the
  official train split is the trainable pool; the official test split is
  the untouched global test set.
- **Dry Bean** (no official split): one stratified global split
  (``workload.dataset.train_split``, e.g. ``0.8``) separates a
  train/validation pool from the untouched test pool. This split is
  reseeded per run from the ``global_split`` substream (see
  :doc:`determinism`) — every run seed legitimately gets its own split,
  which is the correct way to obtain independent repetitions for the
  bootstrap statistics in :doc:`analysis`. All algorithms compared at the
  *same* seed still see the identical split, because it depends only on
  the run seed, never on the algorithm.

Features are standardized (zero mean, unit variance) for Dry Bean, fit on
the trainable pool only and then applied to the test pool, so no test
information leaks into preprocessing.

Agent partitioning
----------------------

Only the trainable pool is partitioned across agents, using
``data_distribution.name``:

- ``iid``: samples are shuffled and split into num_agents nearly-equal
  contiguous chunks.
- ``dirichlet``: a per-class Dirichlet(``alpha``) draw assigns each class's
  samples across agents; smaller ``alpha`` produces stronger label skew.
- ``groups``: agents and classes are both divided at random into ``num_groups``
  groups. ``majority_share`` of each class goes to the agents of its own group
  and the rest is spread over the other groups. Agents of one group have the
  same label mix, up to rounding. Groups do not follow the order of the agents,
  so neighbors in a ring are not in the same group by design.

Each agent then reserves ~10% of its own assigned partition as local
validation data (used for hyperparameter tuning and best-checkpoint
selection — never the global test set). If any agent's resulting train
split would have fewer than 10 samples, the **entire partition is retried**
deterministically (continuing to draw from the same ``data_partition``
substream) up to 100 attempts, after which the run fails with an explicit
error rather than silently proceeding with too little data.

``rfl expand`` additionally performs a coarse, expand-time feasibility
check (``num_agents * 10`` against each dataset's known trainable-pool
size) so an obviously-impossible combination is rejected before any run
starts.

Canonical classes
---------------------

Every dataset assigns numeric class IDs deterministically: sorted-by-label
order for Dry Bean (independent of seed), and the dataset's own fixed
label order for MNIST/FashionMNIST/CIFAR-10. ``classes.csv`` (one per
experiment, not per run) records the ``class_id -> class_label`` mapping.
