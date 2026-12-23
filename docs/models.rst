Model and trainer registries
=============================

Model registry
------------------

Four model families are registered, sufficient to cover every documented
dataset family:

- ``mlp{h1}_{h2}_...``: a parametrized multilayer perceptron whose hidden
  layer sizes are parsed directly from the identifier (``mlp64_32`` =
  hidden sizes ``(64, 32)``). Valid for every dataset kind (image inputs
  are flattened).
- ``cnn_small``: a small two-conv-block CNN. Valid only for image
  datasets.
- ``mobilenet_v3_small``: ``torchvision.models.mobilenet_v3_small``,
  always constructed with ``weights=None`` (never pretrained — pretrained
  weights are an uncontrolled external input that would break
  reproducibility from the run seed alone). Its first convolution is
  rebuilt for non-3-channel input (e.g. grayscale MNIST/FashionMNIST).
  Valid only for image datasets.
- ``resnet8_gn``: an 8-layer residual network with 78,000 weights, using the
  CIFAR layout of He et al. (2016) with group normalization. Prefer it to
  ``cnn_small`` for CIFAR-10. Batch normalization keeps running statistics that
  depend on each agent's own labels, which makes averaged models worse under
  label skew. Valid only for image datasets.

A workload pairs one dataset with one compatible model
(``workload.model.name`` must belong to a family in the dataset's
``compatible_model_families``); ``rfl expand`` rejects incompatible pairs
before writing any queue files.

Deterministic initialization
--------------------------------

Every model is constructed inside ``torch.random.fork_rng``, seeded from
the ``model_init`` substream for ``(run_seed, owner_id)``, so construction
is fully reproducible per model owner and never leaks or reads global
PyTorch RNG state used elsewhere in the run.

Trainer registry
--------------------

Only the optimizer/loss identifiers that appear in the authoritative grid
template are implemented: ``optimizer: adam`` (``torch.optim.Adam``) and
``loss: cross_entropy`` (``torch.nn.CrossEntropyLoss``). The registries are
structured as simple name-to-factory dispatch, so adding another optimizer
or loss is a one-line addition (see :doc:`extending`).

Local training
------------------

``training.local_train.train_local`` runs one owner's local epochs,
seeding mini-batch shuffling and any operator-level randomness (dropout)
from the ``data_loader`` substream for ``(owner_id, call_index)`` — each
call gets its own independent, still fully reproducible draw. It returns
the completed optimizer-step and training-sample counts used for budget
accounting.

FedProx adds a proximal term, ``(mu / 2) * sum(||theta - theta_reference||^2)``,
anchored to the model each agent received at the start of the current
round; the penalty itself is an independently unit-tested pure function
(``training.proximal.proximal_penalty``).
