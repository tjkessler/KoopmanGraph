Installation
============

You need Python 3.10 to 3.14.

.. code-block:: bash

   pip install git+https://github.com/tjkessler/KoopmanGraph.git

These pages describe the next release, so this command installs from the repository. Version
0.20.0 on PyPI (``pip install koopman-graph``) does not have
:class:`~koopman_graph.uq.JointForecastUQ`, ``noise_levels``, or ``node_kinds``. It has
`its own documentation <https://koopmangraph.readthedocs.io/en/stable/>`_.

This also installs PyTorch (2.8 to 2.15) and PyTorch Geometric. Check that it works:

.. code-block:: bash

   python -c "import koopman_graph; print(koopman_graph.__version__)"
   koopman-graph --version

Then continue with the :doc:`quickstart`. With `uv <https://docs.astral.sh/uv/>`_, write
``uv pip install`` instead of ``pip install`` anywhere on this page.

.. _upgrading:

Upgrading
---------

In the next version, :class:`~koopman_graph.adaptation.KoopmanObserver` takes the noise levels and
the uncertainty of the start from the fit of a
:class:`~koopman_graph.baselines.GraphDMDBaseline` unless you pass your own, so its estimates
change. Files that this model saves cannot be read by earlier versions.

With version 0.20, :class:`~koopman_graph.adaptation.KoopmanObserver` gives other estimates
for a :class:`~koopman_graph.baselines.GraphDMDBaseline`. Files that this model saves
cannot be read by earlier versions.

Version 0.19 fixes least-squares fits that could be wrong without a warning. Fit a model
again if its data have

- a node or channel that never changes, or two that are always equal,
- gaps, or nodes that come and go,
- values far from zero compared with their movement, or nodes at very different levels.

Version 0.17 corrects several defaults and diagnostics, so numbers change and some models
should be trained again. The migration lists in the `changelog
<https://github.com/tjkessler/KoopmanGraph/blob/main/CHANGELOG.md>`_ give the details for
each version. Saved models of earlier versions still load. To repeat an earlier result
exactly, install the version that you used, for example ``koopman-graph==0.16.0``.

Other ways to install
---------------------

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - You want
     - Command
   * - A fixed version, to repeat a result
     - ``pip install koopman-graph==VERSION``, from the `release list
       <https://pypi.org/project/koopman-graph/#history>`_
   * - Changes that are not released yet
     - ``pip install git+https://github.com/tjkessler/KoopmanGraph.git``
   * - The tutorials, data files, and benchmarks
     - Clone the repository, as shown below

.. code-block:: bash

   git clone https://github.com/tjkessler/KoopmanGraph.git
   cd KoopmanGraph
   pip install -e ".[examples,mpc]" jupyterlab
   jupyter lab examples/

The dataset files and tutorial notebooks are only in the repository, not in the package
on PyPI. To change the library itself, follow `CONTRIBUTING.md
<https://github.com/tjkessler/KoopmanGraph/blob/main/CONTRIBUTING.md>`_.

.. _install-extras:

Optional extras
---------------

The core package covers least squares, neural models, spectra, intervals, and training on
several GPUs. An extra adds the packages for one more feature. Install it by name, for
example ``pip install "koopman-graph[mpc] @ git+https://github.com/tjkessler/KoopmanGraph.git"``;
combine several with commas.

.. list-table::
   :header-rows: 1
   :widths: 18 34 48

   * - Extra
     - Installs
     - You need it to
   * - ``examples``
     - Matplotlib, Jupyter kernel, pandas, SciPy, NetworkX, Gymnasium, PyYAML
     - Run the tutorial notebooks. Notebook 31 also needs ``mpc``. Notebook 15 skips its
       reinforcement-learning part without ``rl``.
   * - ``cli``
     - PyYAML
     - Use YAML files with the :doc:`command line <cli>`. JSON needs nothing extra.
   * - ``mpc``
     - OSQP, SciPy
     - Solve model predictive control problems (:mod:`koopman_graph.mpc`).
   * - ``rl``
     - Gymnasium, Stable-Baselines3
     - Use a trained model as a reinforcement learning environment
       (:mod:`koopman_graph.env`).
   * - ``symmetry``
     - NetworkX
     - Find groups of equivalent nodes automatically (``koopman_auto_orbits=True``).
       Exact symmetries (``koopman_symmetry="isotypic"``) also need
       ``pip install pynauty``.
   * - ``reaction``
     - SciPy
     - Simulate stiff reaction networks.
   * - ``density``
     - SciPy
     - Compute long-run densities, slow modes, and mean arrival times
       (:mod:`koopman_graph.density`). Learning and forecasting need nothing extra.
   * - ``cantera``
     - Cantera 3.2
     - Generate the hydrogen-oxygen dataset.
   * - ``md``
     - MDTraj
     - Read molecular dynamics trajectories.
   * - ``msm``
     - deeptime (not on Python 3.14)
     - Compare with Markov state models.
   * - ``equivariance``
     - e3nn
     - Use :class:`~koopman_graph.nn.E3EquivariantEncoder` for nodes with positions in
       space.
   * - ``explain``
     - Captum
     - Attribute a representation to inputs with integrated gradients.
   * - ``export``
     - ONNX
     - Export a model to ONNX.
   * - ``baselines-ode``
     - torchdiffeq
     - Train the STGODE baseline.
   * - ``lightning``
     - Lightning
     - Train with Lightning Fabric or a Lightning ``Trainer``.
   * - ``ray``
     - Ray Train
     - Search settings, train ensembles in parallel, or train on a Ray cluster.
   * - ``dask``
     - Dask
     - Prepare large datasets in parallel.
   * - ``distributed``
     - ``lightning``, ``ray``, and ``dask``
     - Get all three.
   * - ``dev``, ``docs``
     - Test tools; Sphinx
     - Contribute code or documentation.

These names exist but add no feature yet: ``baselines-graphcast``, ``benchmark``,
``control-lmi``, ``federated``, ``probabilistic``, ``sparse``, ``tda``, and ``tdl``.

Two features use packages that no extra covers: ``pip install h5py`` to read the METR-LA
and PEMS-BAY archives, and ``pip install tensorboard`` for
:class:`~koopman_graph.tracking.TensorBoardFitLogger`.

GPUs
----

**NVIDIA.** Install the PyTorch build for your CUDA version first, with the command from
the `PyTorch selector <https://pytorch.org/get-started/locally/>`_, then
``koopman-graph``. ``uv pip install torch --torch-backend=auto`` picks the build for you.
Check it:

.. code-block:: bash

   python -c "import torch; print(torch.cuda.is_available())"

**Apple silicon.** The normal install is enough. Train with
``model.fit(..., device="mps")``. PyTorch cannot compute eigenvalues or matrix
exponentials there, so the library does those on the CPU.

**When it pays off.** On an Apple laptop, the 20-node quickstart model trained three times
faster on the CPU than on the GPU. With 10,000 nodes the GPU was twice as fast. Start on
the CPU for networks of tens to hundreds of nodes.

Platforms
---------

Every change is tested on Linux with Python 3.10 to 3.14, and on macOS with Python
3.12. Windows is not tested. If something fails there, please `report it
<https://github.com/tjkessler/KoopmanGraph/issues/new?template=bug_report.yml>`_.

.. _install-problems:

If the install fails
--------------------

* **"module 'torch.jit' has no attribute 'script'".** You have PyTorch 2.16, which PyTorch
  Geometric 2.8.1 does not support. Run ``pip install -U koopman-graph "torch<2.16"``.
* **"No matching distribution" for torch.** There is no PyTorch 2.8 for your Python
  version or platform. Check ``python --version``, and use a fresh virtual environment
  with Python 3.10 to 3.14.
* **No GPU is found:** ``torch.cuda.is_available()`` is False. You have a CPU build. Run
  ``pip uninstall torch``, install the CUDA build from the PyTorch selector, and check
  that ``nvidia-smi`` sees the card.
* **No GPU after** ``uv sync`` **in a clone.** The repository asks for the CPU build, because
  its tests run on CPUs. For a GPU, use ``uv venv``, install the PyTorch build you want with
  ``uv pip install``, then ``uv pip install -e .``.
* **The download is very large on Linux.** The default PyTorch build includes CUDA. For a
  CPU-only machine, run
  ``pip install torch --index-url https://download.pytorch.org/whl/cpu`` first.
* **An import error names another package.** You called a feature that needs an extra. The
  message says which one; see :ref:`install-extras`.
