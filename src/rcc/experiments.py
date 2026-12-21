"""Unified Stage 1 (multi-topology selection & freeze) + Stage 2 (OOS multi-city real-OSM) runner."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Sequence

import pandas as pd

from rcc.carla_bridge import sync_carla_reports
from rcc.graph import RoadGraph, build_synthetic_graph, corridor_route, load_osm_cache_subgraph
from rcc.placement import camera_count_for_budget, evaluate_placement_proxy, place_cameras
from rcc.sim import SimSpec, run_episode


def load_config(path: str | Path | None = None) -> dict:
    if path is None:
        p = Path(__file__).resolve().parents[2] / "configs" / "default.json"
    else:
        p = Path(path)
    return json.loads(p.read_text(encoding="utf-8"))


def _build_stage2_graphs(cities: Sequence[str], cfg: dict) -> list[RoadGraph]:
    graphs: list[RoadGraph] = []
    cache_dirs = cfg.get("city_cache_dirs", [])
    sim_cfg = cfg["sim"]
    for idx, city in enumerate(cities):
        g = load_osm_cache_subgraph(
            city, cache_dirs=cache_dirs,
            target_nodes=int(sim_cfg.get("max_osm_nodes", 30)),
            max_tls=int(sim_cfg.get("max_osm_tls", 24)),
            hour=int(sim_cfg.get("peak_hour", 17)),
        )
        if g is None:
            fallback_topos = ["grid_5x5", "diagonal_grid", "bottleneck_hub", "rect_7x4"]
            g = build_synthetic_graph(fallback_topos[idx % len(fallback_topos)])
            g.name = f"{city}_surrogate"
            g.source = "offline_surrogate"
        graphs.append(g)
    return graphs


def _row_key(r: dict) -> tuple:
    return (
        str(r.get("stage", "")),
        str(r.get("experiment", "")),
        str(r.get("network", "")),
        int(r.get("seed", 0)),
        str(r.get("controller", "")),
        str(r.get("placement", "")),
        str(r.get("estimator", "")),
        str(r.get("perception", "")),
        str(r.get("corridor_mode", "")),
        str(r.get("ev_perception", "")),
        str(r.get("ev_preemption", "")),
        round(float(r.get("budget_frac", 0.0)), 3),
        round(float(r.get("p_exc", 0.0)), 3),
        bool(r.get("strict_shell", True)),
    )


def _append_row(csv_path: Path, row: dict, completed_keys: set[tuple]) -> None:
    df = pd.DataFrame([row])
    header = not csv_path.exists()
    df.to_csv(csv_path, mode="a", header=header, index=False)
    completed_keys.add(_row_key(row))


def _load_completed(csv_path: Path) -> set[tuple]:
    if not csv_path.is_file():
        return set()
    df = pd.read_csv(csv_path)
    return {_row_key(r) for r in df.to_dict("records")}


def run_smoke(out_dir: str | Path, cfg_path: str | Path | None = None) -> dict[str, object]:
    """Fast <=15s verification: synthetic + Yazd OSM build, 2 short SUMO episodes, CARLA sync."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cfg = load_config(cfg_path)
    carla_info = sync_carla_reports(cfg["carla_bridge_dir"], out / "carla_sync.json")

    g_syn = build_synthetic_graph("grid_5x5")
    g_yazd = _build_stage2_graphs(["Yazd"], cfg)[0]

    proxy_rows = []
    for g in (g_syn, g_yazd):
        _, corr, _ = corridor_route(g, mode="spanner")
        for m in cfg["placements"]:
            k = camera_count_for_budget(g, 0.30)
            cams = place_cameras(g, k, method=m, corridor_edges=corr, seed=101)
            pr = evaluate_placement_proxy(g, cams, corridor_edges=corr)
            pr.update({"network": g.name, "placement": m, "source": g.source})
            proxy_rows.append(pr)
    pd.DataFrame(proxy_rows).to_csv(out / "placement_proxy.csv", index=False)

    sim_rows = []
    for ctrl in ("maxpressure", "mp_tomo_aware"):
        res = run_episode(SimSpec(
            scenario_name="smoke",
            graph=g_syn,
            seed=101,
            controller=ctrl,
            placement="d_optimal_laplacian",
            estimator="reliability_tomography",
            perception="carla_bytetrack",
            budget_frac=0.30,
            duration_s=120.0,
            demand_end_s=90.0,
            ev_depart_s=40.0,
            degrade_start_s=30.0,
            degrade_end_s=90.0,
            carla_override=carla_info["e16_d_cells"],
            net_cache_dir=str(out / "nets"),
        ))
        res.update({"stage": "smoke", "experiment": "smoke", "strict_shell": True, "p_exc": 0.0})
        sim_rows.append(res)
    pd.DataFrame(sim_rows).to_csv(out / "smoke_runs.csv", index=False)
    summary = {
        "carla_bridge_available": carla_info["bridge_available"],
        "yazd_source": g_yazd.source,
        "yazd_nodes": len(g_yazd.nodes),
        "yazd_tls": len(g_yazd.tls_nodes),
        "smoke_rows": len(sim_rows),
    }
    (out / "smoke_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def run_suite(
    mode: str = "quick",
    out_dir: str | Path = "results/quick",
    cfg_path: str | Path | None = None,
    cities: Sequence[str] | None = None,
) -> Path:
    """Run full Stage 1 (general multi-topology selection + freeze) and Stage 2 (OOS multi-city)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cfg = load_config(cfg_path)
    sim_cfg = cfg["sim"]
    carla_info = sync_carla_reports(cfg["carla_bridge_dir"], out / "carla_sync.json")
    carla_cells = carla_info["e16_d_cells"]
    replay_csv = os.path.expanduser(cfg.get("pacc_replay_csv", ""))

    dur_s = 360.0 if mode == "quick" else float(sim_cfg["duration_s"])
    dem_s = 280.0 if mode == "quick" else float(sim_cfg["demand_end_s"])
    ev_dep = 110.0 if mode == "quick" else float(sim_cfg["ev_depart_s"])
    deg_s = 90.0 if mode == "quick" else float(sim_cfg["degrade_start_s"])
    deg_e = 250.0 if mode == "quick" else float(sim_cfg["degrade_end_s"])

    seeds_s1 = cfg["seeds"]["quick"] if mode == "quick" else cfg["seeds"]["full_stage1"]
    seeds_s2 = cfg["seeds"]["quick"] if mode == "quick" else cfg["seeds"]["full_stage2"]

    csv_path = out / "all_runs.csv"
    done = _load_completed(csv_path)
    net_cache = str(out / "nets")

    stage1_graphs = [build_synthetic_graph(t) for t in cfg["stage1_topologies"]]

    proxy_rows = []
    for g in stage1_graphs:
        _, corr, _ = corridor_route(g, mode="spanner")
        for b in cfg["camera_budgets"]:
            k = camera_count_for_budget(g, b)
            for pm in cfg["placements"]:
                cams = place_cameras(g, k, method=pm, corridor_edges=corr, seed=101)
                pr = evaluate_placement_proxy(g, cams, corridor_edges=corr)
                pr.update({"network": g.name, "budget_frac": b, "placement": pm})
                proxy_rows.append(pr)
    pd.DataFrame(proxy_rows).to_csv(out / "stage1_placement_proxy.csv", index=False)

    budgets_run = [0.15, 0.30, 0.50, 1.00]
    place_run = ["random", "betweenness", "greedy_coverage", "d_optimal_laplacian"] if mode == "quick" else cfg["placements"]
    for g in stage1_graphs:
        for s in seeds_s1[: (2 if mode == "quick" else 8)]:
            for b in budgets_run:
                for pm in place_run:
                    k_meta = {
                        "stage": "stage1", "experiment": "budget_placement", "network": g.name,
                        "seed": s, "controller": "mp_tomo_aware", "placement": pm,
                        "estimator": "reliability_tomography", "perception": "carla_bytetrack",
                        "corridor_mode": "spanner", "ev_perception": "ev_fused_hmm",
                        "ev_preemption": "confidence_gated_preempt", "budget_frac": b,
                        "p_exc": 0.0, "strict_shell": True,
                    }
                    if _row_key(k_meta) in done:
                        continue
                    res = run_episode(SimSpec(
                        scenario_name="s1_budget", graph=g, seed=s,
                        controller="mp_tomo_aware", placement=pm, estimator="reliability_tomography",
                        perception="carla_bytetrack", budget_frac=b,
                        duration_s=dur_s, demand_end_s=dem_s, ev_depart_s=ev_dep,
                        degrade_start_s=deg_s, degrade_end_s=deg_e,
                        replay_csv=replay_csv, carla_override=carla_cells, net_cache_dir=net_cache,
                    ))
                    res.update(k_meta)
                    _append_row(csv_path, res, done)

    perc_run = ["oracle", "thinning", "carla_bytetrack", "heterogeneous_fault"] if mode == "quick" else cfg["perception_modes"]
    for g in stage1_graphs:
        for s in seeds_s1:
            for perc in perc_run:
                for ctrl in cfg["controllers"]:
                    est = "laplacian_tomography" if ctrl == "maxpressure" else "reliability_tomography"
                    k_meta = {
                        "stage": "stage1", "experiment": "ctrl_perception", "network": g.name,
                        "seed": s, "controller": ctrl, "placement": "d_optimal_laplacian",
                        "estimator": est, "perception": perc, "corridor_mode": "spanner",
                        "ev_perception": "ev_fused_hmm", "ev_preemption": "confidence_gated_preempt",
                        "budget_frac": 0.30, "p_exc": 0.0, "strict_shell": True,
                    }
                    if _row_key(k_meta) in done:
                        continue
                    res = run_episode(SimSpec(
                        scenario_name="s1_ctrl_perc", graph=g, seed=s,
                        controller=ctrl, placement="d_optimal_laplacian", estimator=est,
                        perception=perc, budget_frac=0.30,
                        duration_s=dur_s, demand_end_s=dem_s, ev_depart_s=ev_dep,
                        degrade_start_s=deg_s, degrade_end_s=deg_e,
                        replay_csv=replay_csv, carla_override=carla_cells, net_cache_dir=net_cache,
                    ))
                    res.update(k_meta)
                    _append_row(csv_path, res, done)

            for est in cfg["estimators"]:
                k_meta = {
                    "stage": "stage1", "experiment": "est_ablation", "network": g.name,
                    "seed": s, "controller": "mp_tomo_aware", "placement": "d_optimal_laplacian",
                    "estimator": est, "perception": "heterogeneous_fault", "corridor_mode": "spanner",
                    "ev_perception": "ev_fused_hmm", "ev_preemption": "confidence_gated_preempt",
                    "budget_frac": 0.30, "p_exc": 0.0, "strict_shell": True,
                }
                if _row_key(k_meta) in done:
                    continue
                res = run_episode(SimSpec(
                    scenario_name="s1_est", graph=g, seed=s,
                    controller="mp_tomo_aware", placement="d_optimal_laplacian", estimator=est,
                    perception="heterogeneous_fault", budget_frac=0.30,
                    duration_s=dur_s, demand_end_s=dem_s, ev_depart_s=ev_dep,
                    degrade_start_s=deg_s, degrade_end_s=deg_e,
                    replay_csv=replay_csv, carla_override=carla_cells, net_cache_dir=net_cache,
                ))
                res.update(k_meta)
                _append_row(csv_path, res, done)

    for g in stage1_graphs[: (2 if mode == "quick" else 4)]:
        for s in seeds_s1[: (3 if mode == "quick" else 10)]:
            for cm in cfg["corridor_modes"]:
                for evp in cfg["ev_perception_modes"]:
                    for prm in cfg["ev_preemption_modes"]:
                        k_meta = {
                            "stage": "stage1", "experiment": "ev_corridor", "network": g.name,
                            "seed": s, "controller": "mp_tomo_aware", "placement": "d_optimal_laplacian",
                            "estimator": "reliability_tomography", "perception": "carla_bytetrack",
                            "corridor_mode": cm, "ev_perception": evp, "ev_preemption": prm,
                            "budget_frac": 0.30, "p_exc": 0.0, "strict_shell": True,
                        }
                        if _row_key(k_meta) in done:
                            continue
                        res = run_episode(SimSpec(
                            scenario_name="s1_ev", graph=g, seed=s,
                            controller="mp_tomo_aware", placement="d_optimal_laplacian",
                            estimator="reliability_tomography", perception="carla_bytetrack",
                            corridor_mode=cm, ev_perception=evp, ev_preemption=prm,
                            budget_frac=0.30, duration_s=dur_s, demand_end_s=dem_s,
                            ev_depart_s=ev_dep, degrade_start_s=deg_s, degrade_end_s=deg_e,
                            replay_csv=replay_csv, carla_override=carla_cells, net_cache_dir=net_cache,
                        ))
                        res.update(k_meta)
                        _append_row(csv_path, res, done)

            for p_fault, strict in ((0.0, True), (0.02, True), (0.10, True), (0.10, False)):
                k_meta = {
                    "stage": "stage1", "experiment": "safety_shell", "network": g.name,
                    "seed": s, "controller": "mp_tomo_aware", "placement": "d_optimal_laplacian",
                    "estimator": "reliability_tomography", "perception": "carla_bytetrack",
                    "corridor_mode": "spanner", "ev_perception": "ev_fused_hmm",
                    "ev_preemption": "confidence_gated_preempt", "budget_frac": 0.30,
                    "p_exc": p_fault, "strict_shell": strict,
                }
                if _row_key(k_meta) in done:
                    continue
                res = run_episode(SimSpec(
                    scenario_name="s1_safety", graph=g, seed=s,
                    controller="mp_tomo_aware", placement="d_optimal_laplacian",
                    estimator="reliability_tomography", perception="carla_bytetrack",
                    budget_frac=0.30, duration_s=dur_s, demand_end_s=dem_s,
                    ev_depart_s=ev_dep, degrade_start_s=deg_s, degrade_end_s=deg_e,
                    strict_shell=strict, p_exc=p_fault, p_slow=p_fault, slow_ms=300.0,
                    replay_csv=replay_csv, carla_override=carla_cells, net_cache_dir=net_cache,
                ))
                res.update(k_meta)
                _append_row(csv_path, res, done)

    df_all = pd.read_csv(csv_path)
    df_s1_cp = df_all[(df_all["stage"] == "stage1") & (df_all["experiment"] == "ctrl_perception")]
    best_ctrl = str(df_s1_cp.groupby("controller")["network_loss_s"].mean().idxmin()) if not df_s1_cp.empty else "mp_tomo_aware"
    df_s1_bp = df_all[(df_all["stage"] == "stage1") & (df_all["experiment"] == "budget_placement")]
    best_place = str(df_s1_bp.groupby("placement")["network_loss_s"].mean().idxmin()) if not df_s1_bp.empty else "d_optimal_laplacian"
    df_s1_est = df_all[(df_all["stage"] == "stage1") & (df_all["experiment"] == "est_ablation")]
    best_est = str(df_s1_est.groupby("estimator")["network_loss_s"].mean().idxmin()) if not df_s1_est.empty else "reliability_tomography"

    frozen = {
        "selected_controller": best_ctrl,
        "selected_placement": best_place,
        "selected_estimator": best_est,
        "selected_corridor_mode": "spanner",
        "selected_ev_perception": "ev_fused_hmm",
        "selected_ev_preemption": "confidence_gated_preempt",
        "budget_frac": 0.30,
    }
    (out / "frozen_config.json").write_text(json.dumps(frozen, indent=2), encoding="utf-8")

    target_cities = list(cities) if cities else list(cfg["stage2_cities"])
    stage2_graphs = _build_stage2_graphs(target_cities, cfg)
    s2_ctrls = list(dict.fromkeys(["fixed", "actuated", "va_g", "maxpressure", "mp_aware", "mp_bias_aware", "mp_tomo_aware", "fuzzy_sugeno", best_ctrl]))
    s2_percs = ["oracle", "carla_bytetrack", "heterogeneous_fault"]

    for g in stage2_graphs:
        for s in seeds_s2:
            for perc in s2_percs:
                for ctrl in s2_ctrls:
                    est = best_est if ctrl == best_ctrl else ("laplacian_tomography" if ctrl == "maxpressure" else "reliability_tomography")
                    k_meta = {
                        "stage": "stage2", "experiment": "oos_multicity", "network": g.name,
                        "seed": s, "controller": ctrl, "placement": best_place,
                        "estimator": est, "perception": perc, "corridor_mode": "spanner",
                        "ev_perception": "ev_fused_hmm", "ev_preemption": "confidence_gated_preempt",
                        "budget_frac": 0.30, "p_exc": 0.0, "strict_shell": True,
                    }
                    if _row_key(k_meta) in done:
                        continue
                    res = run_episode(SimSpec(
                        scenario_name="s2_oos", graph=g, seed=s,
                        controller=ctrl, placement=best_place, estimator=est,
                        perception=perc, budget_frac=0.30,
                        duration_s=dur_s, demand_end_s=dem_s, ev_depart_s=ev_dep,
                        degrade_start_s=deg_s, degrade_end_s=deg_e,
                        replay_csv=replay_csv, carla_override=carla_cells, net_cache_dir=net_cache,
                    ))
                    res.update(k_meta)
                    _append_row(csv_path, res, done)

    return csv_path
