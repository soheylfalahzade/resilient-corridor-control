"""Sparse camera placement strategies: random, centrality, submodular coverage, D-optimal, A-optimal."""
from __future__ import annotations

import math
from typing import Sequence

import networkx as nx
import numpy as np

from rcc.graph import RoadGraph


def covered_edges(g: RoadGraph, cams: Sequence[str]) -> set[str]:
    cam_set = set(cams)
    return {eid for eid, e in g.edges.items() if e.u in cam_set or e.v in cam_set}


def camera_count_for_budget(g: RoadGraph, budget_frac: float) -> int:
    cands = g.candidate_camera_nodes()
    if not cands:
        return 0
    if budget_frac >= 0.999:
        return len(cands)
    return max(1, min(len(cands), int(round(budget_frac * len(cands)))))


def _prior_precision(g: RoadGraph, lam: float, mu: float) -> tuple[list[str], dict[str, int], np.ndarray]:
    eids, L = g.edge_line_laplacian(weight_by_tier=True)
    m = len(eids)
    idx = {e: i for i, e in enumerate(eids)}
    P0 = lam * L + mu * np.eye(m, dtype=float)
    return eids, idx, P0


def _node_edge_indices(g: RoadGraph, cands: Sequence[str], idx: dict[str, int]) -> dict[str, list[int]]:
    out: dict[str, list[int]] = {}
    for n in cands:
        out[n] = [idx[eid] for eid in g.incident_edges(n) if eid in idx]
    return out


def place_cameras(
    g: RoadGraph,
    k: int,
    method: str = "d_optimal_laplacian",
    corridor_edges: Sequence[str] = (),
    lam: float = 0.5,
    mu: float = 0.25,
    seed: int = 0,
) -> list[str]:
    """Select k camera-equipped junctions from g.candidate_camera_nodes()."""
    cands = g.candidate_camera_nodes()
    if k <= 0 or not cands:
        return []
    if k >= len(cands):
        return list(cands)

    if method == "random":
        rng = np.random.default_rng(seed)
        return sorted(rng.choice(cands, size=k, replace=False).tolist())

    if method == "betweenness":
        dg = g.to_digraph("tt_ff_s")
        bc = nx.betweenness_centrality(dg, weight="weight")
        return sorted(cands, key=lambda n: (-bc.get(n, 0.0), n))[:k]

    if method in ("greedy_coverage", "corridor_weighted"):
        corr = set(corridor_edges)
        weights = {}
        for eid, e in g.edges.items():
            w = 1.0
            if method == "corridor_weighted":
                w = (3.0 if eid in corr else 1.0) * (1.25 if e.tier == "arterial" else 1.0) * max(1.0, e.peak_ratio)
            weights[eid] = w
        inc_map = {n: set(g.incident_edges(n)) for n in cands}
        chosen: list[str] = []
        covered: set[str] = set()
        remaining = list(cands)
        for _ in range(k):
            best_n = max(
                remaining,
                key=lambda n: (sum(weights[e] for e in inc_map[n] - covered), n),
            )
            chosen.append(best_n)
            covered |= inc_map[best_n]
            remaining.remove(best_n)
        return chosen

    if method == "d_optimal_laplacian":
        # Greedy maximization of log det(P0 + sum_{e in cov(S)} gamma_e e_e e_e^T).
        eids, idx, P0 = _prior_precision(g, lam=lam, mu=mu)
        n_idx = _node_edge_indices(g, cands, idx)
        gamma = np.array([1.0 + 0.5 * (g.edges[e].tier == "arterial") for e in eids], dtype=float)
        P = P0.copy()
        covered_i: set[int] = set()
        chosen = []
        remaining = list(cands)
        sign, cur_ld = np.linalg.slogdet(P)
        for _ in range(k):
            best_n = remaining[0]
            best_gain = -math.inf
            for n in remaining:
                new_i = [i for i in n_idx[n] if i not in covered_i]
                if not new_i:
                    gain = 0.0
                else:
                    # Fast Sylvester determinant identity: det(P + B^T diag(g) B) = det(P) det(I + diag(g) P^{-1}_{new,new})
                    P_inv_blk = np.linalg.solve(P, np.eye(len(eids))[:, new_i])[new_i, :]
                    M = np.eye(len(new_i)) + np.diag(gamma[new_i]) @ P_inv_blk
                    _, gain = np.linalg.slogdet(M)
                if gain > best_gain + 1e-12 or (abs(gain - best_gain) <= 1e-12 and n < best_n):
                    best_gain = float(gain)
                    best_n = n
            chosen.append(best_n)
            for i in n_idx[best_n]:
                if i not in covered_i:
                    P[i, i] += gamma[i]
                    covered_i.add(i)
            remaining.remove(best_n)
            _ = cur_ld + best_gain
        return chosen

    if method == "a_optimal_laplacian":
        # Greedy minimization of tr((P0 + diag(g_obs))^{-1}) via exact Woodbury update.
        eids, idx, P0 = _prior_precision(g, lam=lam, mu=mu)
        m = len(eids)
        n_idx = _node_edge_indices(g, cands, idx)
        gamma = np.array([1.0 + 0.5 * (g.edges[e].tier == "arterial") for e in eids], dtype=float)
        C = np.linalg.inv(P0)
        covered_i = set()
        chosen = []
        remaining = list(cands)
        for _ in range(k):
            best_n = remaining[0]
            best_red = -math.inf
            best_mat = None
            for n in remaining:
                new_i = [i for i in n_idx[n] if i not in covered_i]
                if not new_i:
                    red = 0.0
                    upd = None
                else:
                    g_sub = gamma[new_i]
                    V = C[:, new_i]  # (m, r)
                    S = np.diag(1.0 / g_sub) + C[np.ix_(new_i, new_i)]
                    VS = np.linalg.solve(S, V.T)  # (r, m)
                    red = float(np.sum(V * VS.T))
                    upd = (V, VS)
                if red > best_red + 1e-12 or (abs(red - best_red) <= 1e-12 and n < best_n):
                    best_red = red
                    best_n = n
                    best_mat = upd
            chosen.append(best_n)
            if best_mat is not None:
                V, VS = best_mat
                C = C - V @ VS
            covered_i.update(n_idx[best_n])
            remaining.remove(best_n)
        return chosen

    raise ValueError(f"Unknown placement method: {method}")


def evaluate_placement_proxy(
    g: RoadGraph,
    cams: Sequence[str],
    corridor_edges: Sequence[str] = (),
    lam: float = 0.5,
    mu: float = 0.25,
) -> dict[str, float]:
    """Graph-theoretic observability metrics for a chosen camera set."""
    cov = covered_edges(g, cams)
    m = max(1, len(g.edges))
    corr = set(corridor_edges)
    corr_cov = (len(cov & corr) / len(corr)) if corr else 0.0
    eids, idx, P0 = _prior_precision(g, lam=lam, mu=mu)
    P = P0.copy()
    for eid in cov:
        if eid in idx:
            P[idx[eid], idx[eid]] += 1.0 + 0.5 * (g.edges[eid].tier == "arterial")
    C = np.linalg.inv(P)
    _, ld0 = np.linalg.slogdet(P0)
    _, ld = np.linalg.slogdet(P)
    return {
        "n_cameras": float(len(cams)),
        "edge_coverage_frac": len(cov) / m,
        "corridor_coverage_frac": corr_cov,
        "a_opt_trace_mse": float(np.trace(C) / m),
        "d_opt_info_gain": float(ld - ld0),
    }
