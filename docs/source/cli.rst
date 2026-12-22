Command line
============

``koopman-graph`` trains a model from a config file, saves it, and writes a forecast. Use
it for repeatable runs without a script. The Python API does everything the command line
does and more; see :doc:`quickstart`.

The command comes with the normal install (:doc:`installation`). JSON configs work out of
the box. For YAML, run ``pip install "koopman-graph[cli]"``.

Train and forecast
------------------

From a clone of the repository, train on a small simulated network (a few seconds, mostly loading PyTorch):

.. code-block:: bash

   koopman-graph train --config examples/cli/synthetic_train.json --out runs

.. code-block:: text

   wrote checkpoint: runs/model.kgckpt

Forecast five steps:

.. code-block:: bash

   koopman-graph predict --checkpoint runs/model.kgckpt \
     --data examples/cli/synthetic_train.json --steps 5 --out runs/forecast.pt

.. code-block:: text

   wrote forecast: runs/forecast.pt (steps=5, nodes=8, feature_dim=3)

The forecast starts from the *first* snapshot of ``--data``. Read it in Python:

.. code-block:: python

   import torch

   result = torch.load("runs/forecast.pt", weights_only=False)
   print(len(result["forecasts"]), result["forecasts"][0])

.. code-block:: text

   5 Data(x=[8, 3], edge_index=[2, 14])

Use your own data
-----------------

Save a snapshot sequence to a file. :doc:`data` shows how to build one:

.. code-block:: python

   import numpy as np
   from koopman_graph.data import GraphSnapshotSequence, scaled_temporal_split

   steps, nodes = np.arange(200), np.arange(10)
   phase = 0.3 * steps[:, None] + 0.5 * nodes
   readings = np.stack([np.sin(phase), np.cos(phase)], axis=2)  # time, node, channel
   edges = np.stack([nodes, np.roll(nodes, -1)])
   edge_index = np.concatenate([edges, edges[::-1]], axis=1)  # both directions

   sequence = GraphSnapshotSequence.from_arrays(readings, edge_index)
   split = scaled_temporal_split(sequence, per="channel")
   torch.save(split.train, "train.pt")
   torch.save(split.test, "test.pt")

Then name the file in a config:

.. code-block:: json
   :caption: my_config.json

   {
     "model": {
       "encoder": "gcn",
       "in_channels": 2,
       "hidden_channels": 32,
       "latent_dim": 16,
       "num_layers": 1,
       "koopman": "graph",
       "koopman_parameterization": "stable"
     },
     "data": {"kind": "cached_sequence", "path": "train.pt"},
     "fit": {"epochs": 200, "lr": 0.01},
     "checkpoint": {"path": "mine.kgckpt"}
   }

.. code-block:: bash

   koopman-graph train --config my_config.json --out runs
   koopman-graph predict --checkpoint runs/mine.kgckpt --data test.pt \
     --steps 10 --out runs/mine.pt

The command line does not scale data or compute errors. Scale before saving, as above, and
load the checkpoint in Python to evaluate it:

.. code-block:: python

   from koopman_graph import GraphKoopmanModel

   model = GraphKoopmanModel.load("runs/mine.kgckpt")
   result = model.evaluate(split.test, horizons=(1, 10), scaler=split.scaler)
   print(result.mae_skill > 0.5)

.. code-block:: text

   True

Initial weights are random, so results differ slightly between runs.

A ``.pt`` data file is a Python pickle. It can run code when it is loaded, so use only
files you trust.

Config reference
----------------

A config has two required sections, ``model`` and ``data``, and two optional ones, ``fit``
and ``checkpoint``. An unknown key is an error.

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - ``model``
     - Value
   * - ``encoder`` (required)
     - ``"gcn"``, ``"gat"``, or ``"sage"``.
   * - ``decoder``
     - Must be the same as ``encoder``. Can be left out.
   * - ``in_channels``, ``hidden_channels``, ``latent_dim`` (required)
     - Measurements per node, width of the hidden layers, observables per node.
   * - ``num_layers``
     - Layers in the encoder and in the decoder. Default 2.
   * - ``time_step``
     - Time between snapshots. Default 1.0.
   * - ``koopman``
     - ``"pernode"`` (default) or ``"graph"``, which adds coupling between neighbors.
   * - ``koopman_parameterization``
     - ``"dense"`` (default), ``"stable"``, or another one from the :doc:`questions page <faq>`.
   * - ``dynamics_mode``
     - ``"discrete"`` (default) or ``"continuous"``.
   * - ``control_dim``, ``control_mode``, ``n_delays``, ``koopman_init_mode``,
       ``koopman_init_scale``
     - As in :class:`~koopman_graph.model.GraphKoopmanModel`. ``predict`` cannot pass
       inputs or earlier snapshots, so forecast in Python if you use the first three.

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - ``data``
     - Value
   * - ``kind`` (required)
     - ``"cached_sequence"`` for a file, ``"synthetic_path"`` for a simulated decay on a
       path graph.
   * - ``path``
     - For ``"cached_sequence"``: a ``.pt`` file with a snapshot sequence or a list of
       ``Data``.
   * - ``num_nodes``, ``num_timesteps``, ``feature_dim``, ``seed``
     - For ``"synthetic_path"``. Defaults 8, 40, 3, and 0. ``in_channels`` is another name for
       ``feature_dim``.

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - ``fit``
     - Value
   * - ``epochs``, ``lr``, ``device``
     - Defaults 100, 0.001, and the CPU.
   * - ``seed``
     - Fixes the initial weights and the sampling. Default 0.
   * - ``window_length``, ``batch_size``
     - Train on short windows instead of the whole sequence.
   * - ``max_grad_norm``, ``use_amp``, ``early_stopping_patience``,
       ``early_stopping_min_delta``, ``restore_best_weights``
     - As in :meth:`~koopman_graph.model.GraphKoopmanModel.fit`. There is no validation
       data here, so stopping follows the training loss.

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - ``checkpoint``
     - Value
   * - ``path`` (required in this section)
     - Where to save. A relative path is placed inside ``--out``. Without this section,
       the file is ``artifacts/model.kgckpt``.
   * - ``format``
     - ``"safetensors_v1"`` (default) or ``"legacy_pt"``, a pickle.

Commands and exit codes
-----------------------

* ``koopman-graph train --config FILE [--out DIR]``
* ``koopman-graph predict --checkpoint FILE --data FILE [--steps N] --out FILE``.
  ``--data`` takes a ``.pt`` sequence or a config with a ``data`` section. ``--steps``
  defaults to 5.
* ``koopman-graph benchmark run`` and ``benchmark verify`` check the files of a
  :doc:`benchmark manifest <benchmarks>`. They do not train a model.
* ``koopman-graph --version``

Add ``--help`` to any command for its options.

.. list-table::
   :header-rows: 1
   :widths: 15 85

   * - Exit code
     - Meaning
   * - 0
     - Success.
   * - 1
     - The config, a file, or the run failed. The reason is printed to standard error, for
       example ``error: Unknown config key(s): model.latent_dims``.
   * - 2
     - The command itself was wrong, for example a missing ``--config``.
