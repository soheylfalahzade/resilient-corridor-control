from pathlib import Path
import pandas as pd

from rcc.plots import generate_all_figures
from rcc.report import generate_report


def test_report_and_all_six_figures_render(tmp_path: Path):
    rows = []
    for seed in (1, 2, 3):
        for b in (0.15, 0.30, 0.50, 1.00):
            for pm in ("random", "d_optimal_laplacian"):
                rows.append({
                    "stage": "stage1", "experiment": "budget_placement", "network": "grid_5x5",
                    "seed": seed, "controller": "mp_tomo_aware", "placement": pm,
                    "estimator": "reliability_tomography", "perception": "carla_bytetrack",
                    "corridor_mode": "spanner", "ev_perception": "ev_fused_hmm",
                    "ev_preemption": "confidence_gated_preempt", "budget_frac": b,
                    "p_exc": 0.0, "strict_shell": True, "network_loss_s": 22.0 - 5.0 * b + (2.0 if pm == "random" else 0.0),
                    "corridor_loss_s": 18.0, "network_p95_s": 40.0, "spillback_rate": 0.05,
                    "ev_time_s": 45.0, "tomo_mape": 0.2, "perception_p99_ms": 170.0,
                    "violations_total": 0, "failovers": 0,
                })
        for ctrl, base in (("fixed", 32.0), ("actuated", 24.0), ("fuzzy_sugeno", 28.0), ("maxpressure", 22.0), ("mp_tomo_aware", 17.0)):
            for perc in ("oracle", "carla_bytetrack"):
                rows.append({
                    "stage": "stage1", "experiment": "ctrl_perception", "network": "grid_5x5",
                    "seed": seed, "controller": ctrl, "placement": "d_optimal_laplacian",
                    "estimator": "reliability_tomography", "perception": perc,
                    "corridor_mode": "spanner", "ev_perception": "ev_fused_hmm",
                    "ev_preemption": "confidence_gated_preempt", "budget_frac": 0.30,
                    "p_exc": 0.0, "strict_shell": True, "network_loss_s": base + seed * 0.2,
                    "corridor_loss_s": base - 2.0, "network_p95_s": base * 1.8, "spillback_rate": 0.04,
                    "ev_time_s": 42.0, "tomo_mape": 0.18, "perception_p99_ms": 170.0 if perc != "oracle" else 0.1,
                    "violations_total": 0, "failovers": 0,
                })
        for est, val in (("blind_prior", 24.0), ("reliability_tomography", 18.0)):
            rows.append({
                "stage": "stage1", "experiment": "est_ablation", "network": "grid_5x5",
                "seed": seed, "controller": "mp_tomo_aware", "placement": "d_optimal_laplacian",
                "estimator": est, "perception": "heterogeneous_fault", "corridor_mode": "spanner",
                "ev_perception": "ev_fused_hmm", "ev_preemption": "confidence_gated_preempt",
                "budget_frac": 0.30, "p_exc": 0.0, "strict_shell": True, "network_loss_s": val,
                "corridor_loss_s": val - 1.0, "network_p95_s": val * 1.6, "spillback_rate": 0.03,
                "ev_time_s": 41.0, "tomo_mape": 0.35 if est == "blind_prior" else 0.19,
                "perception_p99_ms": 165.0, "violations_total": 0, "failovers": 0,
            })
        for prm, ev_t, net_t in (("none", 65.0, 17.0), ("confidence_gated_preempt", 40.0, 17.8), ("hard_preempt", 42.0, 22.0)):
            rows.append({
                "stage": "stage1", "experiment": "ev_corridor", "network": "grid_5x5",
                "seed": seed, "controller": "mp_tomo_aware", "placement": "d_optimal_laplacian",
                "estimator": "reliability_tomography", "perception": "carla_bytetrack",
                "corridor_mode": "spanner", "ev_perception": "ev_fused_hmm", "ev_preemption": prm,
                "budget_frac": 0.30, "p_exc": 0.0, "strict_shell": True, "network_loss_s": net_t,
                "corridor_loss_s": net_t - 1.0, "network_p95_s": 35.0, "spillback_rate": 0.03,
                "ev_time_s": ev_t, "tomo_mape": 0.18, "perception_p99_ms": 168.0,
                "violations_total": 0, "failovers": 0,
            })
        for strict, pe, v in ((True, 0.1, 0), (False, 0.1, 5)):
            rows.append({
                "stage": "stage1", "experiment": "safety_shell", "network": "grid_5x5",
                "seed": seed, "controller": "mp_tomo_aware", "placement": "d_optimal_laplacian",
                "estimator": "reliability_tomography", "perception": "carla_bytetrack",
                "corridor_mode": "spanner", "ev_perception": "ev_fused_hmm",
                "ev_preemption": "confidence_gated_preempt", "budget_frac": 0.30,
                "p_exc": pe, "strict_shell": strict, "network_loss_s": 19.0,
                "corridor_loss_s": 17.0, "network_p95_s": 35.0, "spillback_rate": 0.04,
                "ev_time_s": 43.0, "tomo_mape": 0.19, "perception_p99_ms": 170.0,
                "violations_total": v, "failovers": 4,
            })
        for city in ("Manhattan", "Barcelona", "Amsterdam", "Yazd"):
            for ctrl, nl in (("actuated", 25.0), ("mp_tomo_aware", 19.0)):
                rows.append({
                    "stage": "stage2", "experiment": "oos_multicity", "network": city,
                    "seed": seed, "controller": ctrl, "placement": "d_optimal_laplacian",
                    "estimator": "reliability_tomography", "perception": "carla_bytetrack",
                    "corridor_mode": "spanner", "ev_perception": "ev_fused_hmm",
                    "ev_preemption": "confidence_gated_preempt", "budget_frac": 0.30,
                    "p_exc": 0.0, "strict_shell": True, "network_loss_s": nl,
                    "corridor_loss_s": nl - 1.5, "network_p95_s": 38.0, "spillback_rate": 0.05,
                    "ev_time_s": 44.0, "tomo_mape": 0.2, "perception_p99_ms": 170.0,
                    "violations_total": 0, "failovers": 0,
                })

    pd.DataFrame(rows).to_csv(tmp_path / "all_runs.csv", index=False)
    rep = generate_report(tmp_path)
    figs = generate_all_figures(tmp_path)
    assert rep.is_file() and "Benchmark Evaluation Report" in rep.read_text(encoding="utf-8")
    assert len(figs) == 6
    assert all(p.is_file() and p.with_suffix(".pdf").is_file() for p in figs)
