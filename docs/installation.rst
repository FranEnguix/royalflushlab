Installation
============

Requirements
------------

Royal Flush Lab requires **Python 3.14**. Verify your interpreter before
installing:

.. code-block:: bash

   python --version   # must report 3.14.x

Install from PyPI
------------------

.. code-block:: bash

   python -m pip install royalflushlab

This is the recommended way to install Royal Flush Lab as a regular user;
see https://pypi.org/project/royalflushlab/.

Install from source
--------------------

To work on Royal Flush Lab itself, clone the repository
(https://github.com/FranEnguix/royalflushlab) and install in editable mode:

.. code-block:: bash

   python -m pip install -e '.[dev,docs]'

This installs the ``royalflushlab`` package in editable mode together with
the development tools (``pytest``, ``ruff``, ``mypy``, ``build``,
``twine``) and documentation tools (``sphinx``, ``sphinx_rtd_theme``).

Both console scripts, ``royalflushlab`` and ``rfl`` (an alias), become
available on your ``PATH`` after installation.

Choosing a compute device
-------------------------

Royal Flush Lab depends on ``torch`` and ``torchvision``. A plain
``pip install torch torchvision`` installs a **CPU-only** build on most
platforms; it does **not** automatically enable CUDA acceleration.

To use an NVIDIA GPU, install the CUDA-enabled build matching your driver's
CUDA version *before* installing Royal Flush Lab, following the selector at
https://pytorch.org/get-started/locally/. For example, for CUDA 12.x:

.. code-block:: bash

   python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

Then install Royal Flush Lab as above; it will reuse the already-installed
``torch``/``torchvision`` rather than replacing them, as long as the
version constraints in ``pyproject.toml`` are satisfied.

Verify CUDA is visible to PyTorch:

.. code-block:: bash

   python -c "import torch; print(torch.cuda.is_available())"

The ``runtime.device`` field in an experiment grid accepts ``auto``
(CUDA if available, else CPU), ``cpu``, ``cuda``, or ``mps``.

On a Mac with Apple silicon, ``mps`` runs on the built-in GPU with the
standard PyTorch build. It must be requested by name: ``auto`` uses the CPU
on a Mac, because a small model can be slower on the GPU. Time a short run
on both before choosing, and use one device for a whole study, since time
and energy are not comparable across devices.

Verifying the installation
---------------------------

.. code-block:: bash

   royalflushlab --version
   royalflushlab --help
   rfl --help
