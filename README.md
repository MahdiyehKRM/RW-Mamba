# RW-Mamba

**RW-Mamba: Random-Walk-Guided Token Ordering in Spatio-Temporal Mamba for fMRI Connectome Analysis**

RW-Mamba extends the FST-Mamba framework for dynamic functional connectivity (dFNC) analysis. By leveraging topology-aware Random Walk strategies, it dynamically reorders brain network tokens to preserve spatial connectome geometry and capture long-range temporal dependencies with linear complexity.

### Features
- **Topology-Aware Tokenization:** Graph-driven Random Walk ordering for fMRI connectomes.
- **Spatio-Temporal Mamba:** Linear-time State Space Models (SSMs) replacing quadratic self-attention.
- **SimTB & dFC Support:** Benchmarking and pipeline adaptation for synthetic and real neuroimaging datasets.
