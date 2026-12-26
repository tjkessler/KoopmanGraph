---
title: 'KoopmanGraph: Interpretable linear models of dynamics on networks'
tags:
  - Python
  - Koopman operator
  - dynamic mode decomposition
  - network dynamics
  - graph neural networks
  - PyTorch Geometric
  - spatiotemporal dynamics
  - dynamical systems
authors:
  - name: Travis Kessler
    orcid: 0000-0002-7363-4050
    corresponding: true
    affiliation: 1
affiliations:
  - name: Independent Researcher, United States
    index: 1
date: 17 July 2026
bibliography: paper.bib
---

# Summary

`KoopmanGraph` is a Python library for learning and forecasting spatiotemporal dynamics on graphs. Systems such as power grids, traffic sensor networks, and epidemic contact graphs evolve on fixed topologies where node states interact along edges. The library represents such dynamics with a linear operator that follows the edges of the graph, acting on observables that are either fixed in advance or learned with Graph Neural Networks (GNNs). The eigenvalues and modes of the operator describe how the network oscillates, grows, and decays, and the same operator can be applied to a graph that was not used for training.

Two estimators are provided. `GraphDMDBaseline` fits the operator on a fixed dictionary of observables via least squares. `GraphKoopmanModel` learns the observables: GNN encoders lift node features with message passing; a finite-dimensional Koopman operator propagates latents in discrete or continuous time; and a matching decoder maps predictions back to physical features. It exposes `fit`, `predict`, and `evaluate` for PyTorch Geometric snapshot sequences, multi-step rollouts, and per-horizon metrics. The software is available at \url{https://github.com/tjkessler/KoopmanGraph}.

# Statement of need

Koopman operator theory represents nonlinear dynamics via linear evolution in a lifted observable space [@koopman1931; @Mezic2021; @Lusch2018]. Deep Koopman autoencoders learn encoders and linear propagators jointly for multi-step prediction and spectral analysis. Existing libraries target vector-valued states: `PyKoopman` [@Pan2024] and `PyDMD` [@PyDMD2018] for data-driven approximations including DMD variants, `kooplearn` [@kooplearn2026] for learned evolution operators, and `DLKoopman` [@Dey2023_L4DC] for deep Koopman autoencoders. None of these model information flow along graph edges. For linear models on networks, the R package `GNAR` [@Knight2020GNAR] fits autoregressive processes, and Graph DMD [@Fujii2019GraphDMD] extracts global modes from sequences of adjacency matrices.

`PyTorch Geometric` (PyG) [@Fey/Lenssen/2019] provides GNN infrastructure but not a dedicated Koopman forecasting stack with explicit linear latent dynamics and consistency losses. Spatiotemporal GNN methods such as STGCN [@Yu2018STGCN], DCRNN [@Li2018DCRNN], and Graph WaveNet [@Wu2019WaveNet] learn nonlinear graph maps rather than linear evolution in a learned observable space, and `PyTorch Geometric Temporal` [@Rozemberczki2021PyGT] collects many of them. `KoopmanGraph` includes compact reference implementations of these forecasters for comparison.

Domain studies combine GNNs with Koopman operators [@Mukherjee2022; @Turja2023; @Yu2024WeakForm; @Krishnan2025GKAE], compare GNN and Koopman models on power-grid transients [@Nandanoori2022], or use Koopman-inspired methods to interpret temporal GNNs [@Guerra2024], but typically as bespoke research code. `KoopmanGraph` packages least-squares graph operators, GNN lifting and decoding, learnable Koopman operators, and forward/backward consistency regularization in the spirit of consistent Koopman autoencoders [@Azencot2020] behind a documented `fit`/`predict` API.

# State of the field

While a fixed dictionary of observables is sufficient for many systems, the neural models in `KoopmanGraph` seek an approximately Koopman-invariant subspace spanned by GNN-defined observables on graph-structured states [@Mezic2022]. Invariance is not assumed: residual [@ColbrookTownsend2023ResDMD] and principal-angle [@HaseliCortes2023] diagnostics report it. Topology enters at the encoder and decoder through shared `edge_index` message passing, and optionally in the linear step.

One-step prediction alone does not determine the Koopman matrix, because any invertible latent map can be moved between encoder and operator, a weakness shared by time-lagged autoencoders [@Chen2019TimeLagged]. The default objective therefore adds autoencoding, latent forward consistency, and a short rollout.

# Software design

Each forecast step of the neural model has three stages:

1. **Lifting.** GCN, GAT, GraphSAGE, DiffConv, or graph-transformer encoders map $\mathbf{x}_t \in \mathbb{R}^{N \times F}$ to $\mathbf{z}_t \in \mathbb{R}^{N \times d}$ via `edge_index`.
2. **Linear evolution.** Discrete `KoopmanOperator` applies $\mathbf{K} \in \mathbb{R}^{d \times d}$ via $\mathbf{z}_{t+1} \approx \mathbf{z}_t \mathbf{K}^\top$. Optional `GraphKoopmanOperator` (`koopman="graph"`) uses a factorized self/neighbor form inspired by compositional / networked Koopman constructions [@Li2020CompositionalKoopman; @Mukherjee2022]; the number of parameters does not depend on the graph, so a trained model can be applied to another graph. The `"stable"` parameterization, related to that of @Fan2024StableKoopman, bounds the spectral radius of the whole network on every undirected graph while allowing complex eigenvalues. Continuous `ContinuousKoopmanOperator` learns a matrix-exponential generator with irregular-time `predict_at`.
3. **Reconstruction.** A matching GNN decoder maps latents to $\hat{\mathbf{x}}_{t+1} \in \mathbb{R}^{N \times F}$.

`GraphSnapshotSequence` validates time-ordered PyG snapshots (optional dynamic topology), including control inputs and multi-trajectory fitting. `GraphKoopmanModel.fit` minimizes one-step prediction, autoencoding, forward consistency, and rollout by default, with optional backward consistency [@Azencot2020] and eigenvalue regularization. `predict` rollouts autoregressively; `evaluate` reports per-horizon MAE/RMSE/MAPE; `spectrum` returns operator eigendecomposition with node-space modes.

Extensions include structural stability, Koopman-with-control [@Korda2018; @Proctor2016DMDc], bilinear / control-affine couplings [@Bruder2021], online adaptation, DMD/EDMD with polynomial, RBF, and kernel dictionaries [@Williams2015; @Li2017EDMD], STGCN/DCRNN/Graph WaveNet implementations [@Yu2018STGCN; @Li2018DCRNN; @Wu2019WaveNet], delay-coordinate lifting [@Takens1981; @Brunton2017HAVOK; @Arbabi2017HankelDMD], spectral similarity, deep-ensemble and latent-Gaussian uncertainty, auxiliary-spectral continuous generators, physics-residual and sparsity losses, and hierarchical coarse-graph forecasting. The package is on PyPI as `koopman-graph` [@koopmangraph2026] (Python 3.10+, PyTorch, PyG) with Sphinx docs on Read the Docs.

# Example

Tutorials under `examples/` cover power grids, epidemics, coupled oscillators, traffic, and reaction networks. In one, the operator is fitted to simulated swing-equation transients on eight grids of 36 nodes and applied to an unseen grid of 324 nodes with identical machines and lines. The relative squared error over a 15 s forecast is 0.0058 for angles and frequencies together and 0.026 for the frequencies alone, and the learned modal frequencies are within 2.4% of those of the linearized system. Coupling via the graph Laplacian was selected using a held-out grid; averaging over neighbors resulted in a validation error of 0.37, compared to 0.0054.

# Research impact statement

`KoopmanGraph` is research software with no publications or downstream adoptions to cite at submission. Impact is shown through reproducible benchmarks and tutorials, for which settings, seeds, and result records are kept in the repository. On networks of 60 Kuramoto oscillators, after training on networks of 15, the stable neural operator and the least-squares operator with quadratic observables performed similarly, while the unconstrained neural operator diverged in long forecasts. When only a recorded network of 15 oscillators was of interest, however, conventional DMD had a relative squared error of 0.050, compared to 0.15 for the least-squares operator shared by all nodes. On 50 sensors of the PEMS07 traffic dataset, the least-squares graph operator had a mean absolute error of 29.9 vehicles per five minutes over the following hour, compared to 29.6 for autoregressions without a graph, 31.0 ± 0.1 for a compact STGCN, and 33.4 ± 0.7 for the neural Koopman model. These results indicate that least-squares models, with and without the graph, should be evaluated prior to training a neural model. Open artifacts include PyPI releases through v0.19.0, continuous integration with coverage and notebook tests, Sphinx documentation, and a security policy.

The author uses the library to experiment with Koopman forecasting on networked systems and to lower the barrier for topology-aware Koopman models on standard PyG workflows. Zenodo archives are available through v0.20.0 (DOI: \url{https://doi.org/10.5281/zenodo.25663339}; earlier version DOIs are linked from that record).

# Conclusion

`KoopmanGraph` provides a PyG-native toolkit for fitting, learning, and analyzing Koopman operators on graphs behind a documented `fit`/`predict` workflow.

# AI usage disclosure

Generative AI tools assisted with source code generation and refactoring, test scaffolding, Sphinx documentation and tutorial notebooks, and drafting and copy-editing of this manuscript. The author reviewed, edited, and validated all AI-assisted outputs, made core design and architectural decisions, and takes full responsibility for the accuracy and correctness of the software and this paper.

# Acknowledgements

The author thanks the maintainers of PyTorch Geometric, PyKoopman, and DLKoopman for foundational open-source tooling. The author declares that there are no conflicts of interest. No external financial support was received for this work.

# References
