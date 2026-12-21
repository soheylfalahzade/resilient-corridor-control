# Methods

## Two-Stage Experimental Protocol

1. **Stage 1 (Multi-Topology Selection & Ablation):** Four synthetic street topologies (`grid_5x5`, `rect_7x4`, `bottleneck_hub`, `diagonal_grid`) are compiled with `netconvert` and simulated in SUMO TraCI across camera budgets `K/N in {0.15, 0.30, 0.50, 1.00}`, six placement algorithms, four dense state estimators, six empirical perception models, nine signal controllers, and three EV preemption policies. Stage 1 freezes the winning configuration (`frozen_config.json`) prior to out-of-sample testing.
2. **Stage 2 (Out-of-Sample Multi-City Evaluation):** The frozen configuration and baselines are evaluated without re-tuning on structurally distinct urban OSM districts (`Manhattan`, `Barcelona`, `Amsterdam`, `Yazd`, or custom `--cities`).

## Sparse Camera Placement & Reliability Tomography

- **D-optimal / A-optimal Laplacian Placement:** Treats edge travel-time ratios as a Gaussian Markov Random Field with prior precision `P_0 = lam * L_e + mu * I`, greedily maximizing log-det information gain (D-optimal) or minimizing trace MSE via exact Woodbury updates (A-optimal).
- **Reliability-Weighted Tomography:** Solves `(A^T W A + lam * L_e + mu * I) rho_hat = A^T W y + mu * rho_0`, weighting each camera edge/path measurement by squared calibrated reliability `w_i = r_i(t)^2` so localized sensor faults do not corrupt healthy neighbor estimates.

## Two-Sided Bias-Aware Max-Pressure & SafetyShell

- **Two-Sided Estimation:** Empirical ByteTrack evaluations exhibit positive overcounting bias under ClearNoon ID fragmentation (`id_ratio > 1.3`) and negative recall drop under Fog. `mp_tomo_aware` combines ID-fragmentation damping, reliability-weighted EWMA priors, occlusion compensation, and downstream spillback penalties.
- **Strict SafetyShell:** Enforces minimum green, maximum green, dynamic yellow and all-red clearance phases, and watchdog failovers, guaranteeing zero phase jumps and zero short clearance violations under injected exceptions or latency stalls.
