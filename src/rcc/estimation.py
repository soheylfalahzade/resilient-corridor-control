"""Network state estimation (reliability-weighted Laplacian tomography), queue priors, and occlusion correction."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from rcc.graph import RoadGraph


def estimate_travel_factors(
    g: RoadGraph,
    obs_edge_factors: dict[str, float],
    obs_weights: dict[str, float] | None = None,
    path_obs: Sequence[tuple[Sequence[str], float, float]] = (),
    prior_factors: dict[str, float] | None = None,
    mode: str = "reliability_tomography",
    lam: float = 0.5,
    mu: float = 0.25,
    rho_min: float = 0.8,
    rho_max: float = 6.0,
) -> dict[str, float]:
    """Reconstruct dense edge congestion factors rho_e = tt_e / tt_ff_e across all network links."""
    eids, L = g.edge_line_laplacian(weight_by_tier=True)
    m = len(eids)
    if m == 0:
        return {}
    idx = {e: i for i, e in enumerate(eids)}
    rho0 = np.array(
        [float(prior_factors.get(e, 1.0)) if prior_factors else 1.0 for e in eids],
        dtype=float,
    )

    if mode == "blind_prior" or (not obs_edge_factors and not path_obs):
        return {e: float(np.clip(rho0[i], rho_min, rho_max)) for i, e in enumerate(eids)}

    if mode == "neighbor_interp":
        est = {e: float(rho0[i]) for i, e in enumerate(eids)}
        for e, val in obs_edge_factors.items():
            if e in idx:
                w = float(obs_weights.get(e, 1.0)) if obs_weights else 1.0
                est[e] = w * float(val) + (1.0 - w) * est[e]
        adj: dict[str, list[str]] = {e: [] for e in eids}
        by_node: dict[str, list[str]] = {}
        for eid, edge in g.edges.items():
            by_node.setdefault(edge.u, []).append(eid)
            by_node.setdefault(edge.v, []).append(eid)
        for inc in by_node.values():
            for a in inc:
                for b in inc:
                    if a != b:
                        adj[a].append(b)
        for _ in range(2):
            nxt = dict(est)
            for eid in eids:
                if eid in obs_edge_factors:
                    continue
                vals = []
                ws = []
                for nb in adj[eid]:
                    if nb in obs_edge_factors or est[nb] != rho0[idx[nb]]:
                        w = float(obs_weights.get(nb, 0.5)) if obs_weights else 1.0
                        vals.append(est[nb])
                        ws.append(max(0.05, w))
                if ws:
                    nxt[eid] = float(np.average(vals, weights=ws))
            est = nxt
        return {e: float(np.clip(v, rho_min, rho_max)) for e, v in est.items()}

    if mode not in ("laplacian_tomography", "reliability_tomography"):
        raise ValueError(f"Unknown estimation mode: {mode}")

    use_rel = mode == "reliability_tomography"
    # Build SPD normal equations directly to avoid huge dense design matrix allocations.
    P = lam * L + mu * np.eye(m, dtype=float)
    rhs = mu * rho0

    for eid, val in obs_edge_factors.items():
        if eid not in idx:
            continue
        i = idx[eid]
        r = float(obs_weights.get(eid, 1.0)) if (use_rel and obs_weights is not None) else 1.0
        w = max(1e-4, r * r) if use_rel else 1.0
        P[i, i] += w
        rhs[i] += w * float(val)

    for p_edges, rho_p, r_p in path_obs:
        valid = [e for e in p_edges if e in idx]
        if not valid:
            continue
        ff_w = np.array([max(0.1, g.edges[e].tt_ff_s) for e in valid], dtype=float)
        ff_w /= ff_w.sum()
        a_row = np.zeros(m, dtype=float)
        for e, c in zip(valid, ff_w):
            a_row[idx[e]] += c
        r = float(r_p) if use_rel else 1.0
        w = max(1e-4, r * r) if use_rel else 1.0
        P += w * np.outer(a_row, a_row)
        rhs += w * float(rho_p) * a_row

    rho_hat = np.linalg.solve(P, rhs)
    rho_hat = np.clip(rho_hat, rho_min, rho_max)
    return {e: float(rho_hat[i]) for i, e in enumerate(eids)}


def occlusion_correction_gain(
    q_obs: float,
    camera_height_m: float = 7.0,
    heavy_share: float = 0.10,
    vehicle_pitch_m: float = 7.0,
) -> float:
    """Analytic 3D line-of-sight occlusion compensation factor grounded in OAQE geometry.

    Returns multiplicative gain >= 1.0 correcting shadowed downstream vehicles in long queues.
    """
    if q_obs <= 2.0:
        return 1.0
    # Approximate shadow fraction growing with queue length & heavy-vehicle height ratio, reduced by mast height.
    h_eff = max(3.5, float(camera_height_m))
    h_heavy = 3.2
    shadow_ratio = min(0.32, heavy_share * (h_heavy / h_eff) * math.log1p(q_obs * vehicle_pitch_m / 25.0))
    return 1.0 / max(0.68, 1.0 - shadow_ratio)


@dataclass
class QueuePriorTracker:
    """Reliability-gated EWMA running prior for lane queue counts and edge congestion factors."""

    prior0: float = 4.0
    alpha: float = 0.12
    r_trust: float = 0.75
    lane_priors: dict[str, float] = field(default_factory=dict)
    edge_rho_priors: dict[str, float] = field(default_factory=dict)

    def get_lane_prior(self, lane_id: str) -> float:
        return self.lane_priors.get(lane_id, self.prior0)

    def update_lane(self, lane_id: str, q_obs: float, reliability: float) -> float:
        cur = self.lane_priors.get(lane_id, self.prior0)
        if reliability >= self.r_trust:
            rate = self.alpha * min(1.0, max(0.0, reliability))
            cur = (1.0 - rate) * cur + rate * max(0.0, float(q_obs))
            self.lane_priors[lane_id] = cur
        return cur

    def get_edge_rho_prior(self, edge_id: str, default: float = 1.0) -> float:
        return self.edge_rho_priors.get(edge_id, default)

    def update_edge_rho(self, edge_id: str, rho_obs: float, reliability: float) -> float:
        cur = self.edge_rho_priors.get(edge_id, 1.0)
        if reliability >= self.r_trust:
            rate = 0.08 * min(1.0, max(0.0, reliability))
            cur = (1.0 - rate) * cur + rate * max(0.8, min(6.0, float(rho_obs)))
            self.edge_rho_priors[edge_id] = cur
        return cur


def factor_to_queue_estimate(rho_hat: float, lane_prior: float, lane_cap: float) -> float:
    """Map reconstructed link congestion factor rho_e to estimated queue on an uncovered lane."""
    # Blend running historical prior with excess travel-time delay scaling.
    excess = max(0.0, float(rho_hat) - 1.0)
    q_est = 0.55 * lane_prior + 0.45 * min(lane_cap, max(0.0, lane_cap * (excess / (1.5 + excess))))
    return float(max(0.0, min(lane_cap, q_est)))
