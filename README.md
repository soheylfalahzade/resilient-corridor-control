# resilient-corridor-control

**Network-level traffic signal control and emergency vehicle priority under sparse camera budgets and empirical computer-vision perception errors.**

`resilient-corridor-control` unifies sparse sensor placement, reliability-weighted travel-time tomography, bias-aware anti-spillback signal control, strict fault-tolerant phase safety supervision, and HMM-based emergency preemption into a single two-stage SUMO benchmark suite.

## Architecture Overview

1. **Multi-Topology & Real-OSM Support (`rcc.graph`, `rcc.demand`)**
   - Stage 1 synthetic benchmarks: `grid_5x5`, `rect_7x4`, `bottleneck_hub`, `diagonal_grid`.
   - Stage 2 stratified out-of-sample urban OSM subgraphs (`Manhattan`, `Barcelona`, `Amsterdam`, `Yazd`, or any `--cities`) compiled cleanly via `netconvert` and validated with `sumolib`.
2. **Sparse Camera Placement (`rcc.placement`)**
   - `random`, `betweenness`, `greedy_coverage`, `corridor_weighted`, `d_optimal_laplacian` (log-det gain), and `a_optimal_laplacian` (Woodbury MSE trace reduction).
3. **Dense State & Queue Estimation (`rcc.estimation`)**
   - `blind_prior`, `neighbor_interp`, unweighted `laplacian_tomography`, and `reliability_tomography` paired with reliability-gated EWMA priors and analytic 3D occlusion compensation.
4. **Empirical Perception & CARLA Bridge (`rcc.perception`, `rcc.carla_bridge`)**
   - `oracle`, `thinning`, `detrac_replay`, `rfv_yolov4tiny`, `carla_bytetrack` (empirical overcount/ID-fragmentation + Fog dropout + latency), and `heterogeneous_fault` (localized sensor failures).
   - Read-only `rcc-sync-carla` syncs live E16/E17/E18 CARLA validation artifacts without interfering with active runs.
5. **Controllers, SafetyShell & EV Priority (`rcc.controllers`, `rcc.safety`)**
   - Compares 9 controllers (`fixed`, `actuated`, `va_g`, `maxpressure`, `mp_aware`, `mp_bias_aware`, `mp_oaqe_aware`, `mp_tomo_aware`, `fuzzy_sugeno`), Viterbi HMM EV map-matching, confidence-gated preemption, and a strict `SafetyShell` guaranteeing zero phase/clearance violations.
6. **Inference & Visualization (`rcc.stats`, `rcc.plots`, `rcc.report`)**
   - Exact/Monte Carlo paired sign-flip tests, BCa 95% confidence intervals, Holm-Bonferroni correction, Pareto trade-off fronts, six publication figures (PNG + PDF), and automated negative-results reporting.

## Installation

~~~bash
git clone https://github.com/soheylfalahzade/resilient-corridor-control.git
cd resilient-corridor-control
pip install -e ".[sumo,dev]"
~~~

## Quick Start

~~~bash
pytest
rcc-smoke --out results/smoke
rcc-sync-carla --out results/carla_sync.json
rcc-run --mode quick --out results/quick
rcc-run --run-all --out results/full
~~~

## Documentation

- [`docs/METHODS.md`](docs/METHODS.md)
- [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md)
