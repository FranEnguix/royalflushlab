Royal Flush Lab
================

Royal Flush Lab is the deterministic single-machine experimental variant of
Royal Flush. It preserves the agent-level semantics of the original Royal
Flush platform while providing reproducible scheduling, controlled
execution, and consistent resource accounting for algorithm comparison.

Royal Flush Lab is a Python 3.14 command-line platform for running
reproducible federated-learning experiments for multi-class classification
in a single local process. It supports local and centralized baselines,
centralized coordinator-based FL (FedAvg, FedProx), and decentralized
Consensus-learning and Consensus-weighted learning families, including
synchronous, asynchronous, and coalition-based variants.

Communication and asynchronous execution are simulated with a deterministic
discrete-event scheduler; there is no real networking, threading, or
uncontrolled concurrency.

.. toctree::
   :maxdepth: 2
   :caption: Getting started

   installation
   quickstart
   cli

.. toctree::
   :maxdepth: 2
   :caption: Configuration and semantics

   configuration
   budgets
   rounds
   determinism

.. toctree::
   :maxdepth: 2
   :caption: Data and models

   datasets
   models
   topology

.. toctree::
   :maxdepth: 2
   :caption: Algorithms

   algorithms/index

.. toctree::
   :maxdepth: 2
   :caption: Artifacts and analysis

   artifacts
   checkpoints
   analysis
   comparison_protocol

.. toctree::
   :maxdepth: 2
   :caption: Extending and reference

   extending
   testing
   limitations

Indices and tables
===================

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
