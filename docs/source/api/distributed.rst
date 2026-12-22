Distributed training
====================

.. py:module:: koopman_graph.distributed
   :synopsis: Training in several processes.

.. py:module:: koopman_graph.federated
   :synopsis: Model averaging.

.. py:currentmodule:: None

You need these when one process is too slow. Start your script with ``torchrun`` and call
:func:`~koopman_graph.distributed.run_ddp_fit_loop`, which behaves like ``fit`` in one process.

Several processes with PyTorch
------------------------------

.. autosummary::
   :toctree: generated
   :nosignatures:

   ~koopman_graph.distributed.run_ddp_fit_loop
   ~koopman_graph.distributed.prepare_ddp_model
   ~koopman_graph.distributed.unwrap_model
   ~koopman_graph.distributed.all_reduce_mean
   ~koopman_graph.distributed.average_gradients
   ~koopman_graph.distributed.ddp.resolve_find_unused_parameters
   ~koopman_graph.distributed.init_process_group_from_env
   ~koopman_graph.distributed.barrier
   ~koopman_graph.distributed.get_rank
   ~koopman_graph.distributed.get_world_size
   ~koopman_graph.distributed.is_main_process
   ~koopman_graph.distributed.seed_everything

Sharding data
-------------

.. autosummary::
   :toctree: generated
   :nosignatures:

   ~koopman_graph.distributed.DistributedWindowSampler
   ~koopman_graph.distributed.shard_sequences_for_rank
   ~koopman_graph.distributed.materialize_sequences
   ~koopman_graph.distributed.materialize_window_index_list

Lightning and Ray
-----------------

.. autosummary::
   :toctree: generated
   :nosignatures:

   ~koopman_graph.distributed.fit_with_fabric
   ~koopman_graph.distributed.run_ray_train_fit_loop
   ~koopman_graph.distributed.fit_ensemble_with_ray
   ~koopman_graph.distributed.ray_train.multinode_recipe_enabled

.. py:class:: koopman_graph.distributed.KoopmanLightningModule(model, *, loss_weights=None, extra_losses=None, lr=1e-3, optimizer=torch.optim.Adam, lr_scheduler=None, rollout_horizon=None, rollout_start_indices=None, **optimizer_kwargs)

   Wrap a model as a ``lightning.LightningModule`` so that a Lightning ``Trainer`` can fit it.
   Arguments have the same meaning as in :meth:`GraphKoopmanModel.fit
   <koopman_graph.GraphKoopmanModel.fit>`. The class exists only when Lightning is installed
   (``pip install "koopman-graph[lightning]"``).

Averaging models trained on separate data
-----------------------------------------

.. autosummary::
   :toctree: generated
   :nosignatures:

   ~koopman_graph.federated.federated_average
