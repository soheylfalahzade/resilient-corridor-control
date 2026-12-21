"""Statistical inference suite: exact/MC sign-flip tests, BCa 95% CIs, Holm-Bonferroni adjustment,
Wilcoxon, Cohen's dz, Cliff's delta, Pareto fronts, and falsifiable verdict classification."""
from __future__ import annotations

import itertools
import math
from typing import Sequence

import numpy as np
from scipy import stats as sp_stats


def percentile_ci(values: Sequence[float], alpha: float = 0.05, n_boot: int = 4000, seed: int = 42) -> tuple[float, float]:
    arr = np.asarray(values, dtype=float)
    if arr.size < 2 or np.allclose(arr, arr[0]):
        m = float(np.mean(arr)) if arr.size else 0.0
        return m, m
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
    return float(lo), float(hi)


def bca_ci(values: Sequence[float], alpha: float = 0.05, n_boot: int = 4000, seed: int = 42) -> tuple[float, float]:
    """Bias-Corrected and Accelerated (BCa) bootstrap 95% confidence interval for the mean."""
    arr = np.asarray(values, dtype=float)
    n = arr.size
    if n < 3 or np.allclose(arr, arr[0]):
        return percentile_ci(arr, alpha=alpha, n_boot=n_boot, seed=seed)
    rng = np.random.default_rng(seed)
    theta_hat = float(np.mean(arr))
    idx = rng.integers(0, n, size=(n_boot, n))
    boot = arr[idx].mean(axis=1)
    prop_lt = float(np.mean(boot < theta_hat))
    prop_lt = min(max(prop_lt, 1.0 / (n_boot + 1)), 1.0 - 1.0 / (n_boot + 1))
    z0 = float(sp_stats.norm.ppf(prop_lt))

    s_tot = float(np.sum(arr))
    jack = (s_tot - arr) / (n - 1)
    j_mean = float(np.mean(jack))
    diff = j_mean - jack
    denom = 6.0 * (float(np.sum(diff ** 2)) ** 1.5)
    acc = float(np.sum(diff ** 3)) / denom if abs(denom) > 1e-12 else 0.0

    z_lo = float(sp_stats.norm.ppf(alpha / 2.0))
    z_hi = float(sp_stats.norm.ppf(1.0 - alpha / 2.0))
    def _adj(z: float) -> float:
        num = z0 + z
        den = 1.0 - acc * num
        if abs(den) < 1e-9:
            return 0.5
        return float(sp_stats.norm.cdf(z0 + num / den))

    q_lo = min(max(_adj(z_lo), 0.001), 0.999)
    q_hi = min(max(_adj(z_hi), 0.001), 0.999)
    if q_lo > q_hi:
        q_lo, q_hi = q_hi, q_lo
    lo, hi = np.quantile(boot, [q_lo, q_hi])
    return float(lo), float(hi)


def sign_flip_p(diffs: Sequence[float], two_sided: bool = True, n_mc: int = 20000, seed: int = 42) -> float:
    """Exact paired sign-flip permutation p-value for n <= 16, Monte Carlo otherwise."""
    arr = np.asarray(diffs, dtype=float)
    nz = arr[np.abs(arr) > 1e-12]
    n = nz.size
    if n == 0:
        return 1.0
    obs = abs(float(np.mean(nz))) if two_sided else float(np.mean(nz))
    if n <= 16:
        count = 0
        total = 1 << n
        for signs in itertools.product((-1.0, 1.0), repeat=n):
            val = float(np.dot(nz, signs)) / n
            if (abs(val) >= obs - 1e-12) if two_sided else (val <= obs + 1e-12):
                count += 1
        return float(count / total)
    rng = np.random.default_rng(seed)
    signs = rng.choice((-1.0, 1.0), size=(n_mc, n))
    vals = (signs @ nz) / n
    if two_sided:
        hits = int(np.sum(np.abs(vals) >= obs - 1e-12))
    else:
        hits = int(np.sum(vals <= obs + 1e-12))
    return float((hits + 1) / (n_mc + 1))


def wilcoxon_p(diffs: Sequence[float]) -> float:
    arr = np.asarray(diffs, dtype=float)
    nz = arr[np.abs(arr) > 1e-12]
    if nz.size < 3:
        return 1.0
    try:
        _, p = sp_stats.wilcoxon(nz, zero_method="wilcox", alternative="two-sided")
        return float(p)
    except Exception:
        return 1.0


def holm_adjust(p_values: Sequence[float]) -> list[float]:
    m = len(p_values)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: p_values[i])
    adj = [0.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        val = float(p_values[idx]) * (m - rank)
        running = max(running, val)
        adj[idx] = min(1.0, running)
    return adj


def cohens_dz(diffs: Sequence[float]) -> float:
    arr = np.asarray(diffs, dtype=float)
    if arr.size < 2:
        return 0.0
    sd = float(np.std(arr, ddof=1))
    return float(np.mean(arr) / sd) if sd > 1e-12 else 0.0


def cliffs_delta(a: Sequence[float], b: Sequence[float]) -> float:
    x = np.asarray(a, dtype=float)
    y = np.asarray(b, dtype=float)
    if x.size == 0 or y.size == 0:
        return 0.0
    diff = x[:, None] - y[None, :]
    return float((np.sum(diff > 0) - np.sum(diff < 0)) / (x.size * y.size))


def classify_verdict(
    mean_diff: float,
    ci_hi: float,
    holm_p: float,
    alpha: float = 0.05,
    lower_is_better: bool = True,
    noninf_margin: float = 2.0,
) -> str:
    if lower_is_better:
        if holm_p < alpha and mean_diff < 0.0 and ci_hi < 0.0:
            return "supported"
        if holm_p < alpha and mean_diff > 0.0:
            return "harmful"
        if ci_hi <= noninf_margin:
            return "non-inferior"
        return "inconclusive"
    if holm_p < alpha and mean_diff > 0.0:
        return "supported"
    if holm_p < alpha and mean_diff < 0.0:
        return "harmful"
    return "inconclusive"


def paired_summary(
    a: Sequence[float],
    b: Sequence[float],
    lower_is_better: bool = True,
    n_boot: int = 4000,
    seed: int = 42,
) -> dict[str, float]:
    xa = np.asarray(a, dtype=float)
    xb = np.asarray(b, dtype=float)
    diffs = xa - xb
    lo, hi = bca_ci(diffs, n_boot=n_boot, seed=seed)
    p_sf = sign_flip_p(diffs, two_sided=True, seed=seed)
    p_wx = wilcoxon_p(diffs)
    win = float(np.mean(diffs < -1e-9)) if lower_is_better else float(np.mean(diffs > 1e-9))
    return {
        "n": float(diffs.size),
        "mean_a": float(np.mean(xa)),
        "mean_b": float(np.mean(xb)),
        "mean_diff": float(np.mean(diffs)),
        "median_diff": float(np.median(diffs)),
        "bca_lo": lo,
        "bca_hi": hi,
        "p_signflip": p_sf,
        "p_wilcoxon": p_wx,
        "cohens_dz": cohens_dz(diffs),
        "cliffs_delta": cliffs_delta(xa, xb),
        "win_rate": win,
    }


def build_family_table(
    contrasts: Sequence[tuple[str, Sequence[float], Sequence[float]]],
    lower_is_better: bool = True,
    alpha: float = 0.05,
    noninf_margin: float = 2.0,
    n_boot: int = 4000,
    seed: int = 42,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for name, a, b in contrasts:
        row = paired_summary(a, b, lower_is_better=lower_is_better, n_boot=n_boot, seed=seed)
        row["contrast"] = name
        rows.append(row)
    p_adj = holm_adjust([float(r["p_signflip"]) for r in rows])
    for r, ph in zip(rows, p_adj):
        r["p_holm"] = ph
        r["verdict"] = classify_verdict(
            float(r["mean_diff"]), float(r["bca_hi"]), ph,
            alpha=alpha, lower_is_better=lower_is_better, noninf_margin=noninf_margin,
        )
    return rows


def pareto_front(points: Sequence[dict[str, float]], x_key: str, y_key: str) -> list[dict[str, float]]:
    sorted_pts = sorted(points, key=lambda p: (p[x_key], p[y_key]))
    front: list[dict[str, float]] = []
    best_y = math.inf
    for p in sorted_pts:
        if p[y_key] < best_y - 1e-9:
            front.append(p)
            best_y = p[y_key]
    return front
