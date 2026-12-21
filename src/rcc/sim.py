"""Closed-loop SUMO TraCI simulation runner integrating sparse cameras, tomography,
controllers, SafetyShell, EV HMM/fusion preemption, and empirical latency tracking."""
from __future__ import annotations

import math
import os
import shutil
import sys
import tempfile
import time
import uuid
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from rcc.controllers import BaseController, JunctionInput, PhaseObs, PreemptionPolicy, make_controller
from rcc.demand import generate_routes_xml
from rcc.estimation import QueuePriorTracker, estimate_travel_factors, factor_to_queue_estimate
from rcc.graph import RoadGraph, corridor_route, export_sumo_net, net_to_roadgraph
from rcc.perception import CameraPerception, EVPerception, HMMMapMatcher
from rcc.placement import camera_count_for_budget, covered_edges, place_cameras
from rcc.safety import SafetyShell, TLSMeta


@dataclass(frozen=True)
class SimSpec:
    scenario_name: str
    graph: RoadGraph
    seed: int = 101
    controller: str = "mp_tomo_aware"
    placement: str = "d_optimal_laplacian"
    estimator: str = "reliability_tomography"
    perception: str = "carla_bytetrack"
    corridor_mode: str = "spanner"
    ev_perception: str = "ev_fused_hmm"
    ev_preemption: str = "confidence_gated_preempt"
    budget_frac: float = 0.30
    duration_s: float = 900.0
    demand_end_s: float = 720.0
    bg_period_s: float = 3.8
    corridor_vph: float = 750.0
    ev_depart_s: float | None = 240.0
    ev_preempt_m: float = 90.0
    degrade_start_s: float = 180.0
    degrade_end_s: float = 540.0
    degrade_severity: float = 0.70
    degrade_cond: str = "fog"
    hetero_frac: float = 0.40
    min_green_s: float = 6.0
    max_green_s: float = 40.0
    yellow_s: float = 3.0
    all_red_s: float = 2.0
    strict_shell: bool = True
    p_exc: float = 0.0
    p_slow: float = 0.0
    slow_ms: float = 300.0
    deadline_ms: float = 150.0
    replay_csv: str | None = None
    carla_override: dict | None = None
    peak_hour: int = 17
    net_cache_dir: str | None = None


def _ensure_sumo_tools() -> None:
    sh = os.environ.get("SUMO_HOME", "/usr/share/sumo")
    tools = str(Path(sh) / "tools")
    if tools not in sys.path and Path(tools).is_dir():
        sys.path.append(tools)


def _detect_green_phases(phases: list[Any]) -> tuple[list[int], list[str]]:
    states = [str(p.state) for p in phases]
    greens = [
        i for i, st in enumerate(states)
        if ("G" in st or "g" in st) and ("y" not in st.lower())
    ]
    if not greens and states:
        greens = [0]
    return greens, states


def _ev_target_phase(
    ev_edge: str,
    meta: TLSMeta,
    phase_io: dict[int, list[tuple[str, str]]],
    lane_edge: dict[str, str],
) -> int:
    for p in meta.green_phases:
        for in_l, _ in phase_io.get(p, []):
            if lane_edge.get(in_l) == ev_edge:
                return p
    return meta.green_phases[0]


def run_episode(spec: SimSpec) -> dict[str, Any]:
    """Execute one closed-loop SUMO episode and return comprehensive control & perception metrics."""
    _ensure_sumo_tools()
    import traci

    tmp = Path(tempfile.mkdtemp(prefix="rcc_sim_"))
    conn = None
    try:
        if spec.net_cache_dir:
            net_p = Path(spec.net_cache_dir) / f"{spec.graph.name}.net.xml"
            if not net_p.exists():
                export_sumo_net(spec.graph, net_p)
        else:
            net_p = export_sumo_net(spec.graph, tmp / f"{spec.graph.name}.net.xml")

        g = net_to_roadgraph(net_p, ref=spec.graph)
        _, corr_edges, corr_ff_s = corridor_route(g, mode=spec.corridor_mode, stretch=3.0)
        rou_p = generate_routes_xml(
            g, tmp / "routes.rou.xml", seed=spec.seed, corridor_edges=corr_edges,
            demand_end_s=spec.demand_end_s, bg_period_s=spec.bg_period_s,
            corridor_vph=spec.corridor_vph, ev_depart_s=spec.ev_depart_s,
            peak_hour=spec.peak_hour,
        )

        k_cams = camera_count_for_budget(g, spec.budget_frac)
        cams = place_cameras(g, k_cams, method=spec.placement, corridor_edges=corr_edges, seed=spec.seed)
        cov_edges = covered_edges(g, cams)

        cam_per = CameraPerception(
            mode=spec.perception, seed=spec.seed + 11,
            degrade_start_s=spec.degrade_start_s, degrade_end_s=spec.degrade_end_s,
            degrade_severity=spec.degrade_severity, degrade_cond=spec.degrade_cond,
            hetero_frac=spec.hetero_frac, replay_csv=spec.replay_csv,
            carla_override=spec.carla_override,
        )
        s_rec_cal, b_over_cal = cam_per.calibration_params()
        ev_per = EVPerception(mode=spec.ev_perception, seed=spec.seed + 29)
        hmm = HMMMapMatcher(g)
        preempt_pol = PreemptionPolicy(mode=spec.ev_preemption)
        ctrl: BaseController = make_controller(spec.controller, spec.min_green_s, spec.max_green_s)
        prior_trk = QueuePriorTracker(prior0=4.0, alpha=0.14, r_trust=0.75)

        trip_p = tmp / "tripinfo.xml"
        label = f"rcc_{uuid.uuid4().hex[:10]}"
        traci.start([
            "sumo", "-n", str(net_p), "-r", str(rou_p),
            "--seed", str(spec.seed),
            "--step-length", "1.0",
            "--time-to-teleport", "180",
            "--no-step-log", "true",
            "--no-warnings", "true",
            "--duration-log.disable", "true",
            "--tripinfo-output", str(trip_p),
        ], label=label)
        conn = traci.getConnection(label)

        tls_ids = sorted(conn.trafficlight.getIDList())
        metas: dict[str, TLSMeta] = {}
        phase_io: dict[str, dict[int, list[tuple[str, str]]]] = {}
        lane_edge: dict[str, str] = {}
        lane_cap: dict[str, float] = {}

        all_lanes = [l for l in conn.lane.getIDList() if not l.startswith(":")]
        for lid in all_lanes:
            lane_edge[lid] = str(conn.lane.getEdgeID(lid))
            lane_cap[lid] = max(2.0, float(conn.lane.getLength(lid)) / 7.2)

        for tl in tls_ids:
            logics = conn.trafficlight.getAllProgramLogics(tl)
            if not logics:
                continue
            base = logics[0]
            gp, states = _detect_green_phases(list(base.phases))
            metas[tl] = TLSMeta(tl_id=tl, green_phases=gp, states=states)
            links = conn.trafficlight.getControlledLinks(tl)
            pio: dict[int, list[tuple[str, str]]] = {p: [] for p in gp}
            for p in gp:
                seen_pair: set[tuple[str, str]] = set()
                st = states[p]
                for idx_c, grp in enumerate(links):
                    if idx_c >= len(st) or st[idx_c] not in "Gg" or not grp:
                        continue
                    in_l, out_l = str(grp[0][0]), str(grp[0][1])
                    if in_l.startswith(":") or out_l.startswith(":"):
                        continue
                    if (in_l, out_l) not in seen_pair:
                        seen_pair.add((in_l, out_l))
                        pio[p].append((in_l, out_l))
            phase_io[tl] = pio

            if spec.controller == "actuated":
                act_phases = [
                    traci.trafficlight.Phase(
                        p.duration, p.state,
                        spec.min_green_s if i in gp else p.duration,
                        spec.max_green_s if i in gp else p.duration,
                    )
                    for i, p in enumerate(base.phases)
                ]
                conn.trafficlight.setProgramLogic(
                    tl,
                    traci.trafficlight.Logic("act", traci.constants.TRAFFICLIGHT_TYPE_ACTUATED, 0, act_phases),
                )
                conn.trafficlight.setProgram(tl, "act")

        shell = SafetyShell(
            metas, min_green_s=spec.min_green_s, max_green_s=spec.max_green_s,
            yellow_s=spec.yellow_s, all_red_s=spec.all_red_s,
            deadline_ms=spec.deadline_ms, strict=spec.strict_shell,
            p_exc=spec.p_exc, p_slow=spec.p_slow, slow_ms=spec.slow_ms, seed=spec.seed + 7,
        )

        edge_lanes: dict[str, list[str]] = {}
        for lid, eid in lane_edge.items():
            edge_lanes.setdefault(eid, []).append(lid)

        tomo_mapes: list[float] = []
        dec_ms_list: list[float] = []
        perc_ms_list: list[float] = []
        spill_ticks = 0
        total_tl_ticks = 0
        false_preempt_s = 0.0
        ev_stop_s = 0.0
        ev_crossed = False
        ev_depart_actual: float | None = None
        ev_arrive_actual: float | None = None
        last_ev_road = ""

        prev_vehs_on_lane: dict[str, set[str]] = {}
        rho_hat: dict[str, float] = {eid: 1.0 for eid in g.edges}

        step = 0
        while step < int(spec.duration_s):
            conn.simulationStep()
            t_s = float(conn.simulation.getTime())
            step += 1

            q_true_lane: dict[str, float] = {}
            halt_lane: dict[str, float] = {}
            arr_lane: dict[str, float] = {}
            for lid in all_lanes:
                vids = set(conn.lane.getLastStepVehicleIDs(lid))
                q_true_lane[lid] = float(len(vids))
                halt_lane[lid] = float(conn.lane.getLastStepHaltingNumber(lid))
                prev = prev_vehs_on_lane.get(lid, set())
                arr_lane[lid] = float(len(vids - prev))
                prev_vehs_on_lane[lid] = vids

            rho_true: dict[str, float] = {}
            obs_factors: dict[str, float] = {}
            obs_weights: dict[str, float] = {}
            prior_factors: dict[str, float] = {}

            for eid, e in g.edges.items():
                spd = float(conn.edge.getLastStepMeanSpeed(eid)) if eid in edge_lanes else e.speed_mps
                n_e = sum(q_true_lane.get(l, 0.0) for l in edge_lanes.get(eid, ()))
                rt = 1.0 if n_e <= 0.0 else float(np.clip(e.speed_mps / max(0.8, spd), 1.0, 6.0))
                rho_true[eid] = rt
                prior_factors[eid] = prior_trk.get_edge_rho_prior(eid)

            lane_readings: dict[str, tuple[float, float, float]] = {}
            for eid in cov_edges:
                e = g.edges[eid]
                cam_id = e.v if e.v in cams else e.u
                rs = []
                q_sum_obs = 0.0
                q_sum_true = 0.0
                for lid in edge_lanes.get(eid, ()):
                    qt = q_true_lane.get(lid, 0.0)
                    rd = cam_per.observe(cam_id, lid, qt, t_s)
                    lane_readings[lid] = (rd.count_obs, rd.reliability, rd.id_ratio_est)
                    prior_trk.update_lane(lid, rd.count_obs, rd.reliability)
                    perc_ms_list.append(rd.latency_ms)
                    rs.append(rd.reliability)
                    q_sum_obs += rd.count_obs
                    q_sum_true += qt
                r_edge = float(np.mean(rs)) if rs else 0.9
                ratio_bias = 1.0 if q_sum_true <= 0.5 else np.clip((q_sum_obs + 0.5) / (q_sum_true + 0.5), 0.5, 1.8)
                obs_f = float(np.clip(rho_true[eid] * (0.7 + 0.3 * ratio_bias), 0.8, 6.0))
                obs_factors[eid] = obs_f
                obs_weights[eid] = r_edge
                prior_trk.update_edge_rho(eid, obs_f, r_edge)

            rho_hat = estimate_travel_factors(
                g, obs_edge_factors=obs_factors, obs_weights=obs_weights,
                prior_factors=prior_factors, mode=spec.estimator,
            )
            uncov = [eid for eid in g.edges if eid not in cov_edges]
            if uncov:
                errs = [abs(rho_hat[e] - rho_true[e]) / max(0.5, rho_true[e]) for e in uncov]
                tomo_mapes.append(float(np.mean(errs)))

            active_vehs = set(conn.vehicle.getIDList())
            ev_present = "ev_0" in active_vehs
            ev_x = ev_y = 0.0
            ev_road = ""
            if ev_present:
                if ev_depart_actual is None:
                    ev_depart_actual = t_s
                ex, ey = conn.vehicle.getPosition("ev_0")
                ev_x, ev_y = float(ex), float(ey)
                ev_spd = float(conn.vehicle.getSpeed("ev_0"))
                if ev_spd < 0.5:
                    ev_stop_s += 1.0
                r_raw = str(conn.vehicle.getRoadID("ev_0"))
                if not r_raw.startswith(":"):
                    last_ev_road = r_raw
                if spec.ev_perception == "ev_fused_hmm":
                    ang = math.radians(90.0 - float(conn.vehicle.getAngle("ev_0")))
                    ev_road, _ = hmm.step(ev_x, ev_y, heading_rad=ang)
                else:
                    ev_road = last_ev_road or r_raw
            elif ev_depart_actual is not None and ev_arrive_actual is None:
                ev_arrive_actual = t_s
                ev_crossed = True

            for tl, meta in metas.items():
                if not meta.green_phases:
                    continue
                total_tl_ticks += 1
                t0_dec = time.perf_counter()

                out_lanes = {ol for p in meta.green_phases for _, ol in phase_io[tl].get(p, [])}
                if any(q_true_lane.get(ol, 0.0) / lane_cap.get(ol, 10.0) > 0.85 for ol in out_lanes):
                    spill_ticks += 1

                jx, jy = g.nodes.get(tl, (0.0, 0.0))
                dist_ev = math.hypot(ev_x - jx, ev_y - jy) if ev_present else None
                cam_deg = cam_per._node_affected(tl) and (spec.degrade_start_s <= t_s <= spec.degrade_end_s)
                raw_al, ev_conf, ev_lat = ev_per.detect(dist_ev, ev_present, is_degraded=cam_deg)
                perc_ms_list.append(ev_lat)
                max_dn_occ = max(
                    (q_true_lane.get(ol, 0.0) / lane_cap.get(ol, 10.0) for ol in out_lanes),
                    default=0.0,
                )
                preempt_on, _ = preempt_pol.should_preempt(tl, raw_al, ev_conf, dt_s=1.0, dn_occ=max_dn_occ)
                override_g: int | None = None
                if preempt_on:
                    if not ev_present or (dist_ev is not None and dist_ev > spec.ev_preempt_m * 1.6):
                        false_preempt_s += 1.0
                    override_g = _ev_target_phase(ev_road or last_ev_road, meta, phase_io[tl], lane_edge)

                if spec.controller == "actuated":
                    if override_g is not None:
                        conn.trafficlight.setPhase(tl, override_g)
                    dec_ms_list.append((time.perf_counter() - t0_dec) * 1000.0)
                    continue

                p_obs_list: list[PhaseObs] = []
                for p in meta.green_phases:
                    pairs = phase_io[tl].get(p, [])
                    qi_obs = qo_obs = qi_pri = qo_pri = qi_tom = qo_tom = 0.0
                    ci = co = arr_sum = halt_sum = 0.0
                    ri_vals: list[float] = []
                    ro_vals: list[float] = []
                    id_i_vals: list[float] = []
                    id_o_vals: list[float] = []
                    cov_in = False
                    cov_out = False
                    for in_l, out_l in pairs:
                        e_in = lane_edge.get(in_l, "")
                        e_out = lane_edge.get(out_l, "")
                        cap_i = lane_cap.get(in_l, 15.0)
                        cap_o = lane_cap.get(out_l, 15.0)
                        ci += cap_i
                        co += cap_o
                        pi = prior_trk.get_lane_prior(in_l)
                        po = prior_trk.get_lane_prior(out_l)
                        qi_pri += pi
                        qo_pri += po
                        ti = factor_to_queue_estimate(rho_hat.get(e_in, 1.0), pi, cap_i)
                        to = factor_to_queue_estimate(rho_hat.get(e_out, 1.0), po, cap_o)
                        qi_tom += ti
                        qo_tom += to
                        if in_l in lane_readings:
                            cov_in = True
                            qo, rel, idr = lane_readings[in_l]
                            qi_obs += qo
                            ri_vals.append(rel)
                            id_i_vals.append(idr)
                            arr_sum += arr_lane.get(in_l, 0.0)
                            halt_sum += halt_lane.get(in_l, 0.0)
                        else:
                            qi_obs += ti
                            ri_vals.append(0.45)
                        if out_l in lane_readings:
                            cov_out = True
                            qo2, rel2, idr2 = lane_readings[out_l]
                            qo_obs += qo2
                            ro_vals.append(rel2)
                            id_o_vals.append(idr2)
                        else:
                            qo_obs += to
                            ro_vals.append(0.45)

                    p_obs_list.append(PhaseObs(
                        phase_idx=p,
                        q_in_obs=qi_obs, q_out_obs=qo_obs,
                        q_in_prior=qi_pri, q_out_prior=qo_pri,
                        q_in_tomo=qi_tom, q_out_tomo=qo_tom,
                        r_in=float(np.mean(ri_vals)) if ri_vals else 0.5,
                        r_out=float(np.mean(ro_vals)) if ro_vals else 0.5,
                        cap_in=max(2.0, ci), cap_out=max(2.0, co),
                        is_covered_in=cov_in, is_covered_out=cov_out,
                        id_ratio_in=float(np.mean(id_i_vals)) if id_i_vals else 1.0,
                        id_ratio_out=float(np.mean(id_o_vals)) if id_o_vals else 1.0,
                        arrivals_in=arr_sum, halting_in=halt_sum,
                    ))

                j_inp = JunctionInput(
                    tl_id=tl, t_s=t_s,
                    current_phase=shell.current_green(tl),
                    elapsed_s=shell.elapsed(tl),
                    min_green_s=spec.min_green_s,
                    max_green_s=spec.max_green_s,
                    phases=p_obs_list,
                    s_rec_cal=s_rec_cal,
                    b_over_cal=b_over_cal,
                )
                ryg, _, _ = shell.step(tl, dt_s=1.0, propose_fn=lambda ji=j_inp: ctrl.decide(ji, dt_s=1.0), override_green=override_g)
                conn.trafficlight.setRedYellowGreenState(tl, ryg)
                dec_ms_list.append((time.perf_counter() - t0_dec) * 1000.0)

        undrained = int(conn.vehicle.getIDCount())
        conn.close()
        conn = None

        cor_losses: list[float] = []
        oth_losses: list[float] = []
        all_losses: list[float] = []
        ev_dur = spec.duration_s - (spec.ev_depart_s or 0.0)
        if trip_p.exists():
            root_el = ET.parse(trip_p).getroot()
            for ti in root_el.findall("tripinfo"):
                vid = ti.attrib.get("id", "")
                loss = float(ti.attrib.get("timeLoss", 0.0))
                dur = float(ti.attrib.get("duration", 0.0))
                if vid == "ev_0":
                    ev_dur = dur
                    ev_crossed = True
                    continue
                all_losses.append(loss)
                if vid.startswith("cor_"):
                    cor_losses.append(loss)
                else:
                    oth_losses.append(loss)

        net_loss_mean = float(np.mean(all_losses)) if all_losses else 0.0
        net_loss_p95 = float(np.percentile(all_losses, 95)) if all_losses else 0.0
        cor_loss_mean = float(np.mean(cor_losses)) if cor_losses else net_loss_mean
        oth_loss_mean = float(np.mean(oth_losses)) if oth_losses else net_loss_mean
        spill_rate = spill_ticks / max(1, total_tl_ticks)
        gridlock_flag = 1.0 if (undrained > 25 or spill_rate > 0.35) else 0.0
        n_tls = max(1, len(metas))
        switches_per_h = (shell.metrics.switches / n_tls) * (3600.0 / max(1.0, spec.duration_s))

        return {
            "scenario": spec.scenario_name,
            "network": g.name,
            "source": g.source,
            "seed": spec.seed,
            "controller": spec.controller,
            "placement": spec.placement,
            "estimator": spec.estimator,
            "perception": spec.perception,
            "corridor_mode": spec.corridor_mode,
            "ev_perception": spec.ev_perception,
            "ev_preemption": spec.ev_preemption,
            "budget_frac": spec.budget_frac,
            "n_cameras": len(cams),
            "n_tls": len(metas),
            "corridor_ff_s": corr_ff_s,
            "corridor_loss_s": cor_loss_mean,
            "other_loss_s": oth_loss_mean,
            "network_loss_s": net_loss_mean,
            "network_p95_s": net_loss_p95,
            "ev_time_s": float(ev_dur),
            "ev_stop_s": float(ev_stop_s),
            "ev_crossed": float(1.0 if ev_crossed else 0.0),
            "false_preempt_s": float(false_preempt_s),
            "throughput": len(all_losses),
            "undrained": undrained,
            "spillback_rate": float(spill_rate),
            "gridlock_flag": gridlock_flag,
            "switches_per_h": float(switches_per_h),
            "tomo_mape": float(np.mean(tomo_mapes)) if tomo_mapes else 0.0,
            "decision_p99_ms": float(np.percentile(dec_ms_list, 99)) if dec_ms_list else 0.0,
            "perception_p99_ms": float(np.percentile(perc_ms_list, 99)) if perc_ms_list else 0.0,
            "perception_p50_ms": float(np.percentile(perc_ms_list, 50)) if perc_ms_list else 0.0,
            "failovers": shell.metrics.failovers,
            "exceptions": shell.metrics.exceptions,
            "deadline_misses": shell.metrics.deadline_misses,
            "violations_total": shell.metrics.phase_jumps + shell.metrics.short_yellows + shell.metrics.short_greens,
            "phase_jumps": shell.metrics.phase_jumps,
            "short_yellows": shell.metrics.short_yellows,
            "short_greens": shell.metrics.short_greens,
        }
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass
        shutil.rmtree(tmp, ignore_errors=True)
