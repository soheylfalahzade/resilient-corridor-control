"""Publication-grade figure suite (300 dpi PNG + vector PDF, colorblind-safe Okabe-Ito palette)."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from rcc.stats import bca_ci, holm_adjust, paired_summary, pareto_front

OKABE_ITO = [
    "#0072B2", "#D55E00", "#009E73", "#E69F00",
    "#CC79A7", "#56B4E9", "#F0E442", "#332288",
]


def _style() -> None:
    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
    })


def _save_both(fig: plt.Figure, out_base: Path) -> None:
    out_base.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_base.with_suffix(".png"), dpi=300)
    fig.savefig(out_base.with_suffix(".pdf"))
    plt.close(fig)


def generate_all_figures(results_dir: str | Path, out_dir: str | Path | None = None) -> list[Path]:
    _style()
    rdir = Path(results_dir)
    fdir = Path(out_dir) if out_dir else rdir / "figures"
    fdir.mkdir(parents=True, exist_ok=True)
    csv_p = rdir / "all_runs.csv"
    if not csv_p.is_file():
        return []
    df = pd.read_csv(csv_p)
    saved: list[Path] = []

    sub1 = df[(df["stage"] == "stage1") & (df["experiment"] == "budget_placement")]
    if not sub1.empty:
        fig, ax = plt.subplots(figsize=(6.4, 4.0))
        for i, (pm, grp) in enumerate(sub1.groupby("placement")):
            xs, ys, lo_e, hi_e = [], [], [], []
            for b, bgrp in sorted(grp.groupby("budget_frac")):
                vals = bgrp["network_loss_s"].to_numpy()
                m = float(np.mean(vals))
                lo, hi = bca_ci(vals, n_boot=1500)
                xs.append(b * 100.0)
                ys.append(m)
                lo_e.append(max(0.0, m - lo))
                hi_e.append(max(0.0, hi - m))
            ax.errorbar(xs, ys, yerr=[lo_e, hi_e], marker="o", capsize=3,
                        color=OKABE_ITO[i % len(OKABE_ITO)], label=pm, linewidth=1.8)
        ax.set_xlabel("Camera Budget (% of Signalized Junctions)")
        ax.set_ylabel("Network Mean Time Loss [s]")
        ax.set_title("Stage 1: Sparse Camera Budget vs. Placement Strategy")
        ax.legend(frameon=False, ncol=2)
        p = fdir / "fig1_budget_pareto"
        _save_both(fig, p)
        saved.append(p.with_suffix(".png"))

    sub2 = df[(df["stage"] == "stage1") & (df["experiment"] == "ctrl_perception")]
    if not sub2.empty:
        piv = sub2.groupby(["perception", "controller"])["network_loss_s"].mean().unstack("controller")
        fig, ax = plt.subplots(figsize=(8.6, 4.4))
        ctrls = list(piv.columns)
        percs = list(piv.index)
        x = np.arange(len(percs))
        w = 0.8 / max(1, len(ctrls))
        for i, c in enumerate(ctrls):
            ax.bar(x + (i - len(ctrls) / 2 + 0.5) * w, piv[c].to_numpy(), width=w,
                   color=OKABE_ITO[i % len(OKABE_ITO)], label=c)
        ax.set_xticks(x)
        ax.set_xticklabels(percs, rotation=15, ha="right")
        ax.set_ylabel("Mean Network Time Loss [s]")
        ax.set_title("Stage 1: Controller Robustness Across Empirical Perception Regimes (K/N = 30%)")
        ax.legend(frameon=False, ncol=3)
        p = fdir / "fig2_perception_robustness"
        _save_both(fig, p)
        saved.append(p.with_suffix(".png"))

    if not sub2.empty and "mp_tomo_aware" in sub2["controller"].unique():
        ref = sub2[sub2["controller"] == "mp_tomo_aware"].set_index(["network", "seed", "perception"])["network_loss_s"]
        rows = []
        for c in sorted(sub2["controller"].unique()):
            if c == "mp_tomo_aware":
                continue
            cur = sub2[sub2["controller"] == c].set_index(["network", "seed", "perception"])["network_loss_s"]
            idx = ref.index.intersection(cur.index)
            if len(idx) >= 3:
                ps = paired_summary(ref.loc[idx].to_numpy(), cur.loc[idx].to_numpy(), n_boot=2000)
                ps["label"] = f"mp_tomo_aware - {c}"
                rows.append(ps)
        if rows:
            padj = holm_adjust([r["p_signflip"] for r in rows])
            fig, ax = plt.subplots(figsize=(7.2, max(3.2, 0.45 * len(rows) + 1.2)))
            y = np.arange(len(rows))
            for i, (r, hp) in enumerate(zip(rows, padj)):
                col = OKABE_ITO[2] if (r["mean_diff"] < 0 and hp < 0.05) else (OKABE_ITO[1] if r["mean_diff"] > 0 else "#666666")
                ax.errorbar(r["mean_diff"], i, xerr=[[r["mean_diff"] - r["bca_lo"]], [r["bca_hi"] - r["mean_diff"]]],
                            fmt="o", color=col, capsize=3)
                ax.text(max(r["bca_hi"], r["mean_diff"]) + 0.25, i, f"Holm p={hp:.3f}", va="center", fontsize=8)
            ax.axvline(0.0, color="black", linestyle="--", linewidth=1.0)
            ax.set_yticks(y)
            ax.set_yticklabels([r["label"] for r in rows])
            ax.set_xlabel("Paired Time-Loss Difference [s] (< 0 favors mp_tomo_aware)")
            ax.set_title("Stage 1: Paired Ablation & Baseline Contrasts (BCa 95% CI, Holm)")
            p = fdir / "fig3_ablation_forest"
            _save_both(fig, p)
            saved.append(p.with_suffix(".png"))

    sub4 = df[(df["stage"] == "stage2") & (df["experiment"] == "oos_multicity")]
    if not sub4.empty:
        piv4 = sub4.groupby(["network", "controller"])["network_loss_s"].mean().unstack("controller")
        fig, ax = plt.subplots(figsize=(8.2, 4.2))
        cities = list(piv4.index)
        ctrls = list(piv4.columns)
        x = np.arange(len(cities))
        w = 0.8 / max(1, len(ctrls))
        for i, c in enumerate(ctrls):
            ax.bar(x + (i - len(ctrls) / 2 + 0.5) * w, piv4[c].to_numpy(), width=w,
                   color=OKABE_ITO[i % len(OKABE_ITO)], label=c)
        ax.set_xticks(x)
        ax.set_xticklabels(cities, rotation=12, ha="right")
        ax.set_ylabel("Out-of-Sample Mean Time Loss [s]")
        ax.set_title("Stage 2: Out-of-Sample Multi-City Urban Morphology Generalization")
        ax.legend(frameon=False, ncol=3)
        p = fdir / "fig4_multicity_oos"
        _save_both(fig, p)
        saved.append(p.with_suffix(".png"))

    sub5 = df[(df["stage"] == "stage1") & (df["experiment"] == "ev_corridor")]
    if not sub5.empty:
        grp = sub5.groupby(["ev_perception", "ev_preemption", "corridor_mode"], as_index=False)[["network_loss_s", "ev_time_s"]].mean()
        front = pareto_front(grp.to_dict("records"), "network_loss_s", "ev_time_s")
        fig, ax = plt.subplots(figsize=(6.4, 4.2))
        for i, (prm, g2) in enumerate(grp.groupby("ev_preemption")):
            ax.scatter(g2["network_loss_s"], g2["ev_time_s"], s=55, color=OKABE_ITO[i % len(OKABE_ITO)], label=prm, alpha=0.85)
        if front:
            ax.plot([p["network_loss_s"] for p in front], [p["ev_time_s"] for p in front],
                    "k--", linewidth=1.3, label="Pareto front")
        ax.set_xlabel("Normal-Traffic Mean Time Loss [s]")
        ax.set_ylabel("Emergency-Vehicle Travel Time [s]")
        ax.set_title("EV Priority vs. Network Delay Trade-Off Across Perception & Corridor Modes")
        ax.legend(frameon=False)
        p = fdir / "fig5_ev_tradeoff"
        _save_both(fig, p)
        saved.append(p.with_suffix(".png"))

    sub6 = df[(df["stage"] == "stage1") & (df["experiment"] == "safety_shell")]
    if not sub6.empty:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.4, 3.6))
        g6 = sub6.groupby(["strict_shell", "p_exc"], as_index=False)[["violations_total", "failovers"]].mean()
        labels = [f"{'Strict' if s else 'Raw'} ({int(p*100)}%)" for s, p in zip(g6["strict_shell"], g6["p_exc"])]
        x = np.arange(len(labels))
        ax1.bar(x - 0.18, g6["violations_total"], width=0.35, color=OKABE_ITO[1], label="Violations")
        ax1.bar(x + 0.18, g6["failovers"], width=0.35, color=OKABE_ITO[0], label="Failovers")
        ax1.set_xticks(x)
        ax1.set_xticklabels(labels, rotation=15, ha="right")
        ax1.set_ylabel("Mean Count per Episode")
        ax1.set_title("SafetyShell Fault Injection")
        ax1.legend(frameon=False)

        l_grp = sub2.groupby("perception")["perception_p99_ms"].mean() if not sub2.empty else pd.Series(dtype=float)
        if not l_grp.empty:
            ax2.barh(list(l_grp.index), l_grp.to_numpy(), color=OKABE_ITO[3])
            ax2.axvline(150.0, color="black", linestyle="--", linewidth=1.0, label="150 ms deadline")
            ax2.set_xlabel("p99 Perception Latency [ms]")
            ax2.set_title("End-to-End Pipeline Latency")
            ax2.legend(frameon=False)
        p = fdir / "fig6_safety_and_latency"
        _save_both(fig, p)
        saved.append(p.with_suffix(".png"))

    return saved
