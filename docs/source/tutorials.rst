Tutorials
=========

Every tutorial is a Jupyter notebook that runs on a laptop CPU. Each one asks a question,
compares the answer with a simple reference, and says where the method stops working.

If you are new here, read the first group in order. Otherwise pick the group closest to
your problem.

To run them yourself, clone the repository and install the ``examples`` and ``mpc`` extras:

.. code-block:: bash

   git clone https://github.com/tjkessler/KoopmanGraph
   cd KoopmanGraph
   pip install -e ".[examples,mpc]" jupyterlab
   jupyter lab examples

.. gallery-begin

Start here
----------

Read these five in order. They cover data, fitting, checking, and training.

.. container:: card-grid wide

   .. container:: card

      .. image:: _static/gallery/57.png
         :target: https://github.com/tjkessler/KoopmanGraph/blob/main/examples/57_grid_waves_unseen_network.ipynb
         :alt: Figure from the tutorial: Waves on a power grid you never measured

      `Waves on a power grid you never measured <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/57_grid_waves_unseen_network.ipynb>`__

      Eight recordings of small grids are enough to forecast a grid nine times larger, read its modes, and ask what happens when lines fail.

   .. container:: card

      .. image:: _static/gallery/01.png
         :target: https://github.com/tjkessler/KoopmanGraph/blob/main/examples/01_synthetic_graph.ipynb
         :alt: Figure from the tutorial: Forecast heat on a sensor network

      `Forecast heat on a sensor network <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/01_synthetic_graph.ipynb>`__

      Eight short recordings and a least-squares fit forecast 20 steps with a tenth of the hold-last error, also on a network the model has never seen.

   .. container:: card

      .. image:: _static/gallery/05.png
         :target: https://github.com/tjkessler/KoopmanGraph/blob/main/examples/05_custom_data.ipynb
         :alt: Figure from the tutorial: From CSV files to a forecast

      `From CSV files to a forecast <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/05_custom_data.ipynb>`__

      From two CSV files with missing readings to a temperature forecast that is off by 0.7 °C over 12 hours, against 6.8 °C for repeating the last reading.

   .. container:: card

      .. image:: _static/gallery/08.png
         :target: https://github.com/tjkessler/KoopmanGraph/blob/main/examples/08_loss_stability.ipynb
         :alt: Figure from the tutorial: Why one-step training fails

      `Why one-step training fails <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/08_loss_stability.ipynb>`__

      Trained on one-step prediction alone, a model with a one-step error of 0.03 is off by 26 after ten steps; the default objective stays at 0.08.

   .. container:: card

      .. image:: _static/gallery/10.png
         :target: https://github.com/tjkessler/KoopmanGraph/blob/main/examples/10_advanced_training.ipynb
         :alt: Figure from the tutorial: Which training options matter?

      `Which training options matter? <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/10_advanced_training.ipynb>`__

      More recordings of the system help a little more than the best training option, and the random start alone can double the error.

Forecasting
-----------

.. container:: card-grid wide

   .. container:: card

      .. image:: _static/gallery/58.png
         :target: https://github.com/tjkessler/KoopmanGraph/blob/main/examples/58_lost_at_sea.ipynb
         :alt: Figure from the tutorial: 28,800 bath toys, lost at sea

      `28,800 bath toys, lost at sea <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/58_lost_at_sea.ipynb>`__

      Counts per map cell, even of one toy in a hundred, teach a model how wind and currents carry a crowd. It forecasts five years from the accident, a second spill, and the best place for a ship.

   .. container:: card

      .. image:: _static/gallery/06.png
         :target: https://github.com/tjkessler/KoopmanGraph/blob/main/examples/06_epidemic_ring.ipynb
         :alt: Figure from the tutorial: Forecast an epidemic wave

      `Forecast an epidemic wave <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/06_epidemic_ring.ipynb>`__

      An operator fitted to four outbreaks forecasts new ones ten days ahead with an error of 1.3 percentage points, against 22 for hold-last, and carries over to a new contact network.

   .. container:: card

      .. image:: _static/gallery/12.png
         :target: https://github.com/tjkessler/KoopmanGraph/blob/main/examples/12_irregular_sampling_continuous_time.ipynb
         :alt: Figure from the tutorial: Read the equation of motion from irregular samples

      `Read the equation of motion from irregular samples <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/12_irregular_sampling_continuous_time.ipynb>`__

      A continuous-time model recovers the coefficients of a network of oscillators within 0.002 from randomly timed measurements.

   .. container:: card

      .. image:: _static/gallery/17.png
         :target: https://github.com/tjkessler/KoopmanGraph/blob/main/examples/17_delay_embedding_partial_observability.ipynb
         :alt: Figure from the tutorial: Forecast a wave from half of its state

      `Forecast a wave from half of its state <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/17_delay_embedding_partial_observability.ipynb>`__

      Two snapshots replace the velocity that no sensor measures: the ten-step error falls from 0.38 to 0.08, and to 0.03 with four.

   .. container:: card

      .. image:: _static/gallery/22.png
         :target: https://github.com/tjkessler/KoopmanGraph/blob/main/examples/22_gnn_forecaster_comparison.ipynb
         :alt: Figure from the tutorial: Compare forecasters fairly

      `Compare forecasters fairly <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/22_gnn_forecaster_comparison.ipynb>`__

      Fifteen minutes ahead, two of three neural networks lose to hold-last or beat it, depending on how many gradient steps they get.

   .. container:: card

      .. image:: _static/gallery/24.png
         :target: https://github.com/tjkessler/KoopmanGraph/blob/main/examples/24_nonlinear_chaotic_benchmarks.ipynb
         :alt: Figure from the tutorial: How far ahead can you forecast chaos?

      `How far ahead can you forecast chaos? <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/24_nonlinear_chaotic_benchmarks.ipynb>`__

      With eight past snapshots instead of one, a linear model forecasts the Kuramoto–Sivashinsky equation 19 steps ahead instead of 10.

   .. container:: card

      .. image:: _static/gallery/37.png
         :target: https://github.com/tjkessler/KoopmanGraph/blob/main/examples/37_cross_topology_transfer.ipynb
         :alt: Figure from the tutorial: From small networks to a larger one

      `From small networks to a larger one <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/37_cross_topology_transfer.ipynb>`__

      Models trained on 15-node oscillator networks forecast unseen networks of up to 240 nodes with little loss of accuracy.

   .. container:: card

      .. image:: _static/gallery/42.png
         :target: https://github.com/tjkessler/KoopmanGraph/blob/main/examples/42_traffic_teaching_baselines.ipynb
         :alt: Figure from the tutorial: Seven graph forecasters to compare with

      `Seven graph forecasters to compare with <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/42_traffic_teaching_baselines.ipynb>`__

      Six models on 24 traffic sensors: for some networks the random start alone changes the one-hour error by a factor of two to three.

Modes and spectra
-----------------

What oscillates, how fast it decays, and which nodes move together.

.. container:: card-grid wide

   .. container:: card

      .. image:: _static/gallery/07.png
         :target: https://github.com/tjkessler/KoopmanGraph/blob/main/examples/07_koopman_spectrum.ipynb
         :alt: Figure from the tutorial: Vibration modes, and how to check them

      `Vibration modes, and how to check them <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/07_koopman_spectrum.ipynb>`__

      A test on a held-out recording keeps 46 of 100 fitted modes, of which 42 match a true one, and accepts none on pure noise.

   .. container:: card

      .. image:: _static/gallery/20.png
         :target: https://github.com/tjkessler/KoopmanGraph/blob/main/examples/20_continuous_spectrum_auxiliary_network.ipynb
         :alt: Figure from the tutorial: An oscillator whose frequency depends on its amplitude

      `An oscillator whose frequency depends on its amplitude <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/20_continuous_spectrum_auxiliary_network.ipynb>`__

      A state-dependent operator recovers the law ω = 1 + 0.75 r as 1.02 + 0.74 r, where a fixed matrix knows one frequency.

   .. container:: card

      .. image:: _static/gallery/32.png
         :target: https://github.com/tjkessler/KoopmanGraph/blob/main/examples/32_sindy_operator_identification.ipynb
         :alt: Figure from the tutorial: Finding the equations of a network

      `Finding the equations of a network <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/32_sindy_operator_identification.ipynb>`__

      Sparse regression recovers all eight terms of a network of nerve cells, including the coupling, and reproduces its firing pattern.

   .. container:: card

      .. image:: _static/gallery/36.png
         :target: https://github.com/tjkessler/KoopmanGraph/blob/main/examples/36_koopman_spectral_clustering.ipynb
         :alt: Figure from the tutorial: Which nodes move together?

      `Which nodes move together? <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/36_koopman_spectral_clustering.ipynb>`__

      Clustering the slow modes of a fitted operator finds two hidden groups that the wiring does not show.

   .. container:: card

      .. image:: _static/gallery/51.png
         :target: https://github.com/tjkessler/KoopmanGraph/blob/main/examples/51_spectral_diagnostics.ipynb
         :alt: Figure from the tutorial: When stable eigenvalues still mean growth

      `When stable eigenvalues still mean growth <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/51_spectral_diagnostics.ipynb>`__

      A chain with all eigenvalues inside the unit circle amplifies a pulse 27-fold, and the spectrum's diagnostics show it.

   .. container:: card

      .. image:: _static/gallery/52.png
         :target: https://github.com/tjkessler/KoopmanGraph/blob/main/examples/52_cochain_hodge_modes.ipynb
         :alt: Figure from the tutorial: Flows and their circulating part

      `Flows and their circulating part <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/52_cochain_hodge_modes.ipynb>`__

      The slowest mode of a pipe network is 99 percent circulation, found from flow data and the layout of the pipes.

   .. container:: card

      .. image:: _static/gallery/54.png
         :target: https://github.com/tjkessler/KoopmanGraph/blob/main/examples/54_criticality_monitor.ipynb
         :alt: Figure from the tutorial: Is the network approaching instability?

      `Is the network approaching instability? <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/54_criticality_monitor.ipynb>`__

      A sliding fit tracks the stability margin and raises an alarm 350 to 950 steps before the critical point. It stays silent when only the disturbances grow.

Changing and learned graphs
---------------------------

Links that change, fail, or are unknown.

.. container:: card-grid wide

   .. container:: card

      .. image:: _static/gallery/04.png
         :target: https://github.com/tjkessler/KoopmanGraph/blob/main/examples/04_grid_attention.ipynb
         :alt: Figure from the tutorial: Which way does the wind blow?

      `Which way does the wind blow? <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/04_grid_attention.ipynb>`__

      Links that point downwind cut the ten-step error from 0.30 to 0.19, which attention cannot do.

   .. container:: card

      .. image:: _static/gallery/09.png
         :target: https://github.com/tjkessler/KoopmanGraph/blob/main/examples/09_topology_ablation.ipynb
         :alt: Figure from the tutorial: How much does a wrong network map cost?

      `How much does a wrong network map cost? <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/09_topology_ablation.ipynb>`__

      One wrong link in ten raises the error from 0.025 to 0.039; beyond a quarter it is better to learn all connections from data.

   .. container:: card

      .. image:: _static/gallery/13.png
         :target: https://github.com/tjkessler/KoopmanGraph/blob/main/examples/13_online_adaptation_topology_shock.ipynb
         :alt: Figure from the tutorial: The system changed: update the map or the model?

      `The system changed: update the map or the model? <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/13_online_adaptation_topology_shock.ipynb>`__

      New links need no retraining, a change of physics does; the notebook shows how to tell and how to adapt online.

   .. container:: card

      .. image:: _static/gallery/18.png
         :target: https://github.com/tjkessler/KoopmanGraph/blob/main/examples/18_networked_koopman_dynamic_topology.ipynb
         :alt: Figure from the tutorial: What happens if we connect two networks?

      `What happens if we connect two networks? <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/18_networked_koopman_dynamic_topology.ipynb>`__

      Given the planned links, the model forecasts 30 steps after the connection with an error of 0.02, against 0.19 with the old links.

   .. container:: card

      .. image:: _static/gallery/28.png
         :target: https://github.com/tjkessler/KoopmanGraph/blob/main/examples/28_adaptive_topology_learning.ipynb
         :alt: Figure from the tutorial: Can the graph be learned?

      `Can the graph be learned? <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/28_adaptive_topology_learning.ipynb>`__

      A linear fit recovers 36 of 37 hidden links from 1000 snapshots. The adjacency that a neural model learns depends on the random start; the response of its forecast shows most links every time.

   .. container:: card

      .. image:: _static/gallery/41.png
         :target: https://github.com/tjkessler/KoopmanGraph/blob/main/examples/41_node_churn_presence_masks.ipynb
         :alt: Figure from the tutorial: Sensors that drop out

      `Sensors that drop out <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/41_node_churn_presence_masks.ipynb>`__

      Presence masks keep forecasts accurate with 31 percent of the readings missing, where zero-filling can triple the error.

   .. container:: card

      .. image:: _static/gallery/50.png
         :target: https://github.com/tjkessler/KoopmanGraph/blob/main/examples/50_graph_state_closure.ipynb
         :alt: Figure from the tutorial: Forecasting which links will exist

      `Forecasting which links will exist <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/50_graph_state_closure.ipynb>`__

      Forecasting positions and recomputing the links predicts a moving network eight steps ahead with an F1 score of 0.84.

Operators and stability
-----------------------

Which operator suits which system.

.. container:: card-grid wide

   .. container:: card

      .. image:: _static/gallery/11.png
         :target: https://github.com/tjkessler/KoopmanGraph/blob/main/examples/11_long_horizon_stability.ipynb
         :alt: Figure from the tutorial: Power-grid swings that cannot diverge

      `Power-grid swings that cannot diverge <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/11_long_horizon_stability.ipynb>`__

      On the IEEE 118-bus network an unconstrained model diverges, the stable one cannot, and least squares follows a fault for 50 seconds.

   .. container:: card

      .. image:: _static/gallery/14.png
         :target: https://github.com/tjkessler/KoopmanGraph/blob/main/examples/14_physics_informed_advection.ipynb
         :alt: Figure from the tutorial: Give the model the physics you know

      `Give the model the physics you know <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/14_physics_informed_advection.ipynb>`__

      Adding the upwind values to the latent state cuts the one-step error by more than half; a wrong mechanism changes nothing.

   .. container:: card

      .. image:: _static/gallery/26.png
         :target: https://github.com/tjkessler/KoopmanGraph/blob/main/examples/26_sparse_interpretable_operator.ipynb
         :alt: Figure from the tutorial: Find the few interactions that matter

      `Find the few interactions that matter <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/26_sparse_interpretable_operator.ipynb>`__

      A sparsity penalty finds 18 of 19 true interactions with 2 false ones, where least squares adds 54.

   .. container:: card

      .. image:: _static/gallery/27.png
         :target: https://github.com/tjkessler/KoopmanGraph/blob/main/examples/27_hypergraph_koopman.ipynb
         :alt: Figure from the tutorial: Interactions in groups

      `Interactions in groups <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/27_hypergraph_koopman.ipynb>`__

      Keeping team sizes and meeting counts instead of plain pairs cuts the ten-round error by more than a third.

   .. container:: card

      .. image:: _static/gallery/34.png
         :target: https://github.com/tjkessler/KoopmanGraph/blob/main/examples/34_continuous_networked_operator.ipynb
         :alt: Figure from the tutorial: Samples at irregular times

      `Samples at irregular times <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/34_continuous_networked_operator.ipynb>`__

      A continuous-time model fitted to randomly timed samples forecasts past the training window with an error of 0.002.

   .. container:: card

      .. image:: _static/gallery/35.png
         :target: https://github.com/tjkessler/KoopmanGraph/blob/main/examples/35_symmetry_adapted_operator.ipynb
         :alt: Figure from the tutorial: Sharing parameters between symmetric nodes

      `Sharing parameters between symmetric nodes <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/35_symmetry_adapted_operator.ipynb>`__

      One parameter block per role cuts the forecast error from 0.74 to 0.05 after a single training run.

   .. container:: card

      .. image:: _static/gallery/38.png
         :target: https://github.com/tjkessler/KoopmanGraph/blob/main/examples/38_operator_factorization_ablation.ipynb
         :alt: Figure from the tutorial: What does sharing one operator cost?

      `What does sharing one operator cost? <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/38_operator_factorization_ablation.ipynb>`__

      For identical nodes a graph operator matches a full matrix with about 50 times less data; for very different nodes the full matrix wins in the end.

   .. container:: card

      .. image:: _static/gallery/39.png
         :target: https://github.com/tjkessler/KoopmanGraph/blob/main/examples/39_heterogeneous_relational_koopman.ipynb
         :alt: Figure from the tutorial: Networks with several kinds of links

      `Networks with several kinds of links <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/39_heterogeneous_relational_koopman.ipynb>`__

      Keeping exciting and inhibiting links apart lowers the 10-step error from 0.76 to 0.009.

   .. container:: card

      .. image:: _static/gallery/43.png
         :target: https://github.com/tjkessler/KoopmanGraph/blob/main/examples/43_tdl_sheaf_cell_ablation.ipynb
         :alt: Figure from the tutorial: Does the choice of graph encoder matter?

      `Does the choice of graph encoder matter? <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/43_tdl_sheaf_cell_ablation.ipynb>`__

      Any encoder that sees the neighbors beats one that does not; the differences between graph encoders are about as large as the training noise.

   .. container:: card

      .. image:: _static/gallery/45.png
         :target: https://github.com/tjkessler/KoopmanGraph/blob/main/examples/45_isotypic_symmetry.ipynb
         :alt: Figure from the tutorial: How exact are detected symmetries?

      `How exact are detected symmetries? <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/45_isotypic_symmetry.ipynb>`__

      The fast symmetry search is right for common networks and wrong for very regular ones, where a wrong grouping costs a factor of 20 in accuracy.

   .. container:: card

      .. image:: _static/gallery/49.png
         :target: https://github.com/tjkessler/KoopmanGraph/blob/main/examples/49_multi_hop_factorization.ipynb
         :alt: Figure from the tutorial: Coupling beyond the nearest neighbors

      `Coupling beyond the nearest neighbors <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/49_multi_hop_factorization.ipynb>`__

      Raising the operator's degree from 1 to 2 cuts the error fivefold when nodes feel their neighbors' neighbors.

Control and state estimation
----------------------------

.. container:: card-grid wide

   .. container:: card

      .. image:: _static/gallery/15.png
         :target: https://github.com/tjkessler/KoopmanGraph/blob/main/examples/15_closed_loop_voltage_control_rl.ipynb
         :alt: Figure from the tutorial: Control a grid's voltage with a learned model

      `Control a grid's voltage with a learned model <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/15_closed_loop_voltage_control_rl.ipynb>`__

      Controllers tuned inside the learned model restore the voltage of the simulated 118-bus network within five steps; a simple feedback rule does as well as reinforcement learning.

   .. container:: card

      .. image:: _static/gallery/19.png
         :target: https://github.com/tjkessler/KoopmanGraph/blob/main/examples/19_bilinear_control_koopman.ipynb
         :alt: Figure from the tutorial: When a control multiplies the state

      `When a control multiplies the state <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/19_bilinear_control_koopman.ipynb>`__

      For ventilation, a bilinear control term forecasts a new day with an error of 9 ppm of CO₂; the usual additive term is off by 321 ppm.

   .. container:: card

      .. image:: _static/gallery/25.png
         :target: https://github.com/tjkessler/KoopmanGraph/blob/main/examples/25_kalman_koopman_state_estimation.ipynb
         :alt: Figure from the tutorial: Reconstruct failed sensors

      `Reconstruct failed sensors <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/25_kalman_koopman_state_estimation.ipynb>`__

      A Kalman filter with a graph operator recovers a third of the sensors with an error of 0.24, against 0.44 for the mean of their neighbors.

   .. container:: card

      .. image:: _static/gallery/31.png
         :target: https://github.com/tjkessler/KoopmanGraph/blob/main/examples/31_koopman_mpc_control.ipynb
         :alt: Figure from the tutorial: Steering a network with a learned model

      `Steering a network with a learned model <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/31_koopman_mpc_control.ipynb>`__

      Model predictive control on a model learned from recordings brings ten coupled pendulums to their target as well as a tuned classic controller.

   .. container:: card

      .. image:: _static/gallery/33.png
         :target: https://github.com/tjkessler/KoopmanGraph/blob/main/examples/33_nonstationary_global_local.ipynb
         :alt: Figure from the tutorial: When the dynamics change, adapt or refit?

      `When the dynamics change, adapt or refit? <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/33_nonstationary_global_local.ipynb>`__

      After the coupling jumps, online updates and a sliding refit both return to the noise level within about 50 steps.

Uncertainty and diagnostics
---------------------------

When to believe a forecast or a mode.

.. container:: card-grid wide

   .. container:: card

      .. image:: _static/gallery/16.png
         :target: https://github.com/tjkessler/KoopmanGraph/blob/main/examples/16_spectral_similarity_anomalies.ipynb
         :alt: Figure from the tutorial: Detect that a system has changed

      `Detect that a system has changed <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/16_spectral_similarity_anomalies.ipynb>`__

      Comparing eigenvalues of 20-second windows detects springs that are 25% weaker after 4 seconds and ignores disturbances three times stronger than usual.

   .. container:: card

      .. image:: _static/gallery/21.png
         :target: https://github.com/tjkessler/KoopmanGraph/blob/main/examples/21_uncertainty_quantification.ipynb
         :alt: Figure from the tutorial: Error bars that hold

      `Error bars that hold <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/21_uncertainty_quantification.ipynb>`__

      A raw ensemble's 90% band contains 20% of the measured values; after calibration on two recordings it contains 90%.

   .. container:: card

      .. image:: _static/gallery/30.png
         :target: https://github.com/tjkessler/KoopmanGraph/blob/main/examples/30_conformal_uncertainty.ipynb
         :alt: Figure from the tutorial: How far off could this forecast be?

      `How far off could this forecast be? <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/30_conformal_uncertainty.ipynb>`__

      Conformal intervals keep their promised coverage for quiet and loud nodes, and an adaptive version recovers after the noise triples.

   .. container:: card

      .. image:: _static/gallery/40.png
         :target: https://github.com/tjkessler/KoopmanGraph/blob/main/examples/40_resdmd_pseudospectra.ipynb
         :alt: Figure from the tutorial: Which modes can you trust?

      `Which modes can you trust? <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/40_resdmd_pseudospectra.ipynb>`__

      Residual DMD keeps exactly the 24 true modes out of 84 fitted ones, and none of 84 modes fitted to noise.

   .. container:: card

      .. image:: _static/gallery/46.png
         :target: https://github.com/tjkessler/KoopmanGraph/blob/main/examples/46_representation_explain.ipynb
         :alt: Figure from the tutorial: Which links does a forecast rely on?

      `Which links does a forecast rely on? <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/46_representation_explain.ipynb>`__

      Explanations of a trained model do not separate active from inactive links; a linear fit to the data does.

   .. container:: card

      .. image:: _static/gallery/48.png
         :target: https://github.com/tjkessler/KoopmanGraph/blob/main/examples/48_identification_invariance.ipynb
         :alt: Figure from the tutorial: Are my observables good enough?

      `Are my observables good enough? <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/48_identification_invariance.ipynb>`__

      A set of observables can have no training error and still fail to forecast; leakage and a real forecast sort this out.

   .. container:: card

      .. image:: _static/gallery/53.png
         :target: https://github.com/tjkessler/KoopmanGraph/blob/main/examples/53_latent_rank_selection.ipynb
         :alt: Figure from the tutorial: How many dimensions do the data support?

      `How many dimensions do the data support? <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/53_latent_rank_selection.ipynb>`__

      Held-out forecast error finds the three hidden dimensions in thirty noisy channels.

Domain examples
---------------

.. container:: card-grid wide

   .. container:: card

      .. image:: _static/gallery/02.png
         :target: https://github.com/tjkessler/KoopmanGraph/blob/main/examples/02_ieee118_bus.ipynb
         :alt: Figure from the tutorial: Slow oscillations of a power grid

      `Slow oscillations of a power grid <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/02_ieee118_bus.ipynb>`__

      From 30 seconds of ambient noise, the graph operator finds the five slowest swing frequencies to 1.2%; without the graph the error is 13%.

   .. container:: card

      .. image:: _static/gallery/03.png
         :target: https://github.com/tjkessler/KoopmanGraph/blob/main/examples/03_traffic_network.ipynb
         :alt: Figure from the tutorial: Forecast traffic on a highway network

      `Forecast traffic on a highway network <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/03_traffic_network.ipynb>`__

      On an evening of Los Angeles traffic, a least-squares graph operator cuts the one-hour error of hold-last by 23%, as much as a simple rule does.

   .. container:: card

      .. image:: _static/gallery/44.png
         :target: https://github.com/tjkessler/KoopmanGraph/blob/main/examples/44_graphvamp_md.ipynb
         :alt: Figure from the tutorial: Finding the slow motion of a molecule

      `Finding the slow motion of a molecule <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/44_graphvamp_md.ipynb>`__

      From eight noisy features, a small graph network learns a coordinate that tells a molecule's two shapes apart. A linear fit does as well.

   .. container:: card

      .. image:: _static/gallery/55.png
         :target: https://github.com/tjkessler/KoopmanGraph/blob/main/examples/55_reaction_network_oracles.ipynb
         :alt: Figure from the tutorial: Reading reaction timescales

      `Reading reaction timescales <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/55_reaction_network_oracles.ipynb>`__

      A linear fit to 48 samples returns the exact timescales of a reaction chain; the notebook shows how noise and nonlinearity change that.

   .. container:: card

      .. image:: _static/gallery/56.png
         :target: https://github.com/tjkessler/KoopmanGraph/blob/main/examples/56_reaction_network_koopman.ipynb
         :alt: Figure from the tutorial: Forecasting an enzyme reaction

      `Forecasting an enzyme reaction <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/56_reaction_network_koopman.ipynb>`__

      Polynomial EDMD predicts new experiments two to five times more accurately than a trained network, and a projection makes forecasts conserve atoms.

Scaling and tooling
-------------------

.. container:: card-grid wide

   .. container:: card

      .. image:: _static/gallery/23.png
         :target: https://github.com/tjkessler/KoopmanGraph/blob/main/examples/23_hierarchical_multiresolution.ipynb
         :alt: Figure from the tutorial: Forecast a field from half of its nodes

      `Forecast a field from half of its nodes <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/23_hierarchical_multiresolution.ipynb>`__

      Half of the nodes give a usable five-step forecast of a smooth field if they are spread evenly, and a useless one if they are chosen by value.

   .. container:: card

      .. image:: _static/gallery/29.png
         :target: https://github.com/tjkessler/KoopmanGraph/blob/main/examples/29_large_graph_block_diagonal.ipynb
         :alt: Figure from the tutorial: Training on thousands of nodes

      `Training on thousands of nodes <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/29_large_graph_block_diagonal.ipynb>`__

      Training on sampled pieces keeps the cost per epoch almost flat from 500 to 8000 nodes, with nearly the same accuracy.

   .. container:: card

      .. image:: _static/gallery/47.png
         :target: https://github.com/tjkessler/KoopmanGraph/blob/main/examples/47_benchmark_manifest.ipynb
         :alt: Figure from the tutorial: Make a benchmark result others can check

      `Make a benchmark result others can check <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/47_benchmark_manifest.ipynb>`__

      A manifest and a fingerprint reveal changed data, seeds, metrics, or horizons.

.. gallery-end

Command-line and script examples are in
`examples/cli <https://github.com/tjkessler/KoopmanGraph/tree/main/examples/cli>`_ and
`examples/scripts <https://github.com/tjkessler/KoopmanGraph/tree/main/examples/scripts>`_.
