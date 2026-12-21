"""Empirical perception error models (thinning, UA-DETRAC replay, RFV YOLOv4-tiny, CARLA ByteTrack,
heterogeneous localized faults) plus EV fusion & Viterbi HMM map-matching."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from rcc.graph import RoadGraph

_DATA_DIR = Path(__file__).resolve().parent / "data"


def load_empirical_profiles() -> dict:
    with open(_DATA_DIR / "empirical_profiles.json", encoding="utf-8") as fh:
        return json.load(fh)


def _episode_severity(t_s: float, start_s: float, end_s: float, peak_sev: float) -> float:
    if t_s < start_s or t_s > end_s:
        return 0.0
    ramp = min(20.0, max(1.0, 0.08 * (end_s - start_s)))
    if t_s < start_s + ramp:
        return peak_sev * (t_s - start_s) / ramp
    if t_s > end_s - ramp:
        return peak_sev * (end_s - t_s) / ramp
    return peak_sev


@dataclass(frozen=True)
class PerceptionReading:
    count_obs: float
    reliability: float
    id_ratio_est: float
    latency_ms: float
    is_degraded: bool


class ReplayTable:
    """Optional loader for perception_replay.csv (real detector/monitor frame traces)."""

    def __init__(self, csv_path: str | Path, cond: str = "fog") -> None:
        self.rows: list[tuple[float, float]] = []
        p = Path(os.path.expanduser(str(csv_path)))
        if not p.is_file():
            return
        with open(p, encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                if row.get("cond", "").lower() != cond.lower():
                    continue
                n_gt = float(row.get("n_gt", 0.0) or 0.0)
                if n_gt <= 0.0:
                    continue
                n_det = float(row.get("n_det", 0.0) or 0.0)
                rel = float(row.get("p", 0.5) or 0.5)
                self.rows.append((max(0.0, min(1.8, n_det / n_gt)), max(0.0, min(1.0, rel))))

    def available(self) -> bool:
        return len(self.rows) >= 20


class CameraPerception:
    """Unified queue-count and reliability-score sensor model calibrated to real datasets."""

    def __init__(
        self,
        mode: str = "carla_bytetrack",
        seed: int = 0,
        degrade_start_s: float = 180.0,
        degrade_end_s: float = 540.0,
        degrade_severity: float = 0.7,
        degrade_cond: str = "fog",
        hetero_frac: float = 0.4,
        replay_csv: str | Path | None = None,
        profiles: dict | None = None,
        carla_override: dict | None = None,
    ) -> None:
        self.mode = mode
        self.rng = np.random.default_rng(seed)
        self.degrade_start_s = float(degrade_start_s)
        self.degrade_end_s = float(degrade_end_s)
        self.degrade_severity = float(degrade_severity)
        self.degrade_cond = degrade_cond
        self.hetero_frac = float(hetero_frac)
        self.profiles = profiles if profiles is not None else load_empirical_profiles()
        if carla_override:
            self.carla_cells = carla_override
        else:
            self.carla_cells = self.profiles["carla_bytetrack"]["cells"]
        self.replay: ReplayTable | None = None
        if mode == "detrac_replay" and replay_csv:
            rt = ReplayTable(replay_csv, cond=degrade_cond)
            if rt.available():
                self.replay = rt
        self._rel_state: dict[str, float] = {}
        self._last_count: dict[str, float] = {}
        self._replay_idx: dict[str, int] = {}

    def _node_affected(self, cam_id: str) -> bool:
        if self.mode != "heterogeneous_fault":
            return True
        h = int(hashlib.md5(cam_id.encode("utf-8")).hexdigest()[:8], 16) / float(16**8)
        return h < self.hetero_frac

    def _lag_reliability(self, cam_id: str, r_target: float, lag_alpha: float = 0.28) -> float:
        prev = self._rel_state.get(cam_id, 0.96)
        nxt = (1.0 - lag_alpha) * prev + lag_alpha * r_target
        self._rel_state[cam_id] = float(np.clip(nxt, 0.0, 1.0))
        return self._rel_state[cam_id]

    def _rfv_retention(self, sev: float) -> tuple[float, float]:
        conds = self.profiles["rfv_yolov4tiny"]["conditions"]
        table = conds.get(self.degrade_cond, conds["fog"])
        if sev <= 0.0:
            return 1.0, 0.98
        if "sev_0.5" in table and "sev_1.0" in table:
            if sev <= 0.5:
                u = sev / 0.5
                ret = 1.0 * (1.0 - u) + table["sev_0.5"]["retention"] * u
                rf = 1.0 * (1.0 - u) + table["sev_0.5"]["reliable_frac"] * u
            else:
                u = (sev - 0.5) / 0.5
                ret = table["sev_0.5"]["retention"] * (1.0 - u) + table["sev_1.0"]["retention"] * u
                rf = table["sev_0.5"]["reliable_frac"] * (1.0 - u) + table["sev_1.0"]["reliable_frac"] * u
            return float(ret), float(rf)
        entry = table.get("sev_1.0", {"retention": 1.0 - sev, "reliable_frac": 1.0 - sev})
        return float(1.0 * (1.0 - sev) + entry["retention"] * sev), float(1.0 * (1.0 - sev) + entry["reliable_frac"] * sev)

    def _sample_carla_latency(self, cell: dict) -> float:
        det_ms = float(cell.get("det_ms_mean", 67.5))
        p50 = float(cell.get("trk_p50_ms", 104.0))
        p99 = float(cell.get("trk_p99_ms", 171.0))
        sigma = max(0.05, (math.log(max(p99, p50 + 1.0)) - math.log(max(p50, 1.0))) / 2.326)
        trk_ms = float(self.rng.lognormal(math.log(max(p50, 1.0)), sigma))
        return det_ms + min(trk_ms, float(cell.get("trk_max_ms", 625.0)))

    def observe(self, cam_id: str, lane_id: str, q_true: float, t_s: float) -> PerceptionReading:
        q_true = max(0.0, float(q_true))
        if self.mode == "oracle":
            return PerceptionReading(q_true, 1.0, 1.0, 0.05, False)

        sev = _episode_severity(t_s, self.degrade_start_s, self.degrade_end_s, self.degrade_severity)
        affected = self._node_affected(cam_id)
        eff_sev = sev if affected else 0.0
        degraded = eff_sev > 0.05

        if self.mode == "thinning":
            p_keep = max(0.10, 1.0 - 0.80 * eff_sev)
            cnt = float(self.rng.binomial(int(round(q_true)), p_keep)) if q_true >= 1.0 else 0.0
            r_tar = max(0.05, 1.0 - 0.88 * eff_sev + float(self.rng.normal(0.0, 0.04)))
            return PerceptionReading(cnt, self._lag_reliability(cam_id, r_tar), 1.0, 8.0, degraded)

        if self.mode == "detrac_replay":
            if self.replay is not None and degraded:
                k = self._replay_idx.get(lane_id, int(self.rng.integers(0, len(self.replay.rows))))
                ratio, rel = self.replay.rows[k % len(self.replay.rows)]
                self._replay_idx[lane_id] = k + 1
                cnt = max(0.0, q_true * ratio + float(self.rng.normal(0.0, 0.35)))
                return PerceptionReading(cnt, self._lag_reliability(cam_id, rel), 1.0, 32.0, True)
            ret, rf = self._rfv_retention(eff_sev)
            cnt = float(self.rng.binomial(int(round(q_true)), max(0.05, min(1.0, ret)))) if q_true >= 1.0 else 0.0
            return PerceptionReading(cnt, self._lag_reliability(cam_id, rf), 1.0, 32.0, degraded)

        if self.mode == "rfv_yolov4tiny":
            ret, rf = self._rfv_retention(eff_sev)
            p_keep = max(0.0, min(1.0, ret))
            cnt = float(self.rng.binomial(int(round(q_true)), p_keep)) if q_true >= 1.0 else 0.0
            r_tar = max(0.02, min(0.99, rf + float(self.rng.normal(0.0, 0.05))))
            return PerceptionReading(cnt, self._lag_reliability(cam_id, r_tar), 1.0, 24.0, degraded)

        if self.mode in ("carla_bytetrack", "heterogeneous_fault"):
            # Interpolate empirical CARLA ByteTrack regime (light vs busy, ClearNoon vs Fog).
            busy = q_true >= 6.0
            if degraded:
                c_clr = self.carla_cells["busy_ClearNoon" if busy else "light_ClearNoon"]
                c_fog = self.carla_cells["busy_Fog" if busy else "light_Fog"]
                u = min(1.0, eff_sev / max(0.7, 1e-6))
                recall = (1.0 - u) * c_clr["recall"] + u * c_fog["recall"]
                bias = (1.0 - u) * c_clr["bias"] + u * c_fog["bias"]
                mae = (1.0 - u) * c_clr["mae"] + u * c_fog["mae"]
                id_ratio = (1.0 - u) * c_clr["id_ratio"] + u * c_fog["id_ratio"]
                cell_lat = c_fog
            else:
                cell = self.carla_cells["busy_ClearNoon" if busy else "light_ClearNoon"]
                recall = float(cell["recall"])
                bias = float(cell["bias"])
                mae = float(cell["mae"])
                id_ratio = float(cell["id_ratio"])
                cell_lat = cell

            # Capture BOTH missing recall and ID-fragmentation overcount bias observed in E16_D!
            kept = float(self.rng.binomial(int(round(q_true)), max(0.05, min(1.0, recall)))) if q_true >= 1.0 else 0.0
            over_bias = bias - (recall - 1.0) * q_true * 0.15  # avoid double-subtracting FN dropout
            sigma = max(0.15, mae * math.sqrt(math.pi / 2.0) * 0.65)
            noisy = max(0.0, kept + max(-q_true * 0.5, over_bias * 0.6) + float(self.rng.normal(0.0, sigma)))
            # Model 1-step tracker staleness under heavy degradation spikes.
            if degraded and self.rng.random() < 0.08 * eff_sev and lane_id in self._last_count:
                noisy = self._last_count[lane_id]
            self._last_count[lane_id] = noisy
            # Reliability proxy calibrated to relmon combined AUC (~0.94): drops cleanly on severe fog/id churn.
            r_raw = np.clip(0.95 * recall - 0.18 * max(0.0, id_ratio - 1.35) + float(self.rng.normal(0.0, 0.05)), 0.05, 0.99)
            lat = self._sample_carla_latency(cell_lat)
            return PerceptionReading(float(noisy), self._lag_reliability(cam_id, float(r_raw)), float(id_ratio), lat, degraded)

        raise ValueError(f"Unknown perception mode: {self.mode}")

    def calibration_params(self) -> tuple[float, float]:
        """Nominal ClearNoon debiasing parameters (s_rec, b_over) for bias-aware controllers."""
        if self.mode in ("carla_bytetrack", "heterogeneous_fault"):
            c_l = self.carla_cells["light_ClearNoon"]
            c_b = self.carla_cells["busy_ClearNoon"]
            return 0.5 * (float(c_l["recall"]) + float(c_b["recall"])), 0.5 * (float(c_l["bias"]) + float(c_b["bias"]))
        return 1.0, 0.0


class HMMMapMatcher:
    """Lightweight Viterbi HMM map-matcher over road-graph edges (inspired by evperc)."""

    def __init__(self, g: RoadGraph, sigma_m: float = 12.0, beta_m: float = 25.0) -> None:
        self.g = g
        self.sigma_m = max(1.0, float(sigma_m))
        self.beta_m = max(1.0, float(beta_m))
        self._last_logp: dict[str, float] = {}

    def _dist_to_edge(self, x: float, y: float, eid: str) -> float:
        e = self.g.edges[eid]
        x1, y1 = self.g.nodes[e.u]
        x2, y2 = self.g.nodes[e.v]
        dx, dy = x2 - x1, y2 - y1
        seg2 = dx * dx + dy * dy
        if seg2 <= 1e-6:
            return math.hypot(x - x1, y - y1)
        u = max(0.0, min(1.0, ((x - x1) * dx + (y - y1) * dy) / seg2))
        return math.hypot(x - (x1 + u * dx), y - (y1 + u * dy))

    def step(self, x: float, y: float, heading_rad: float | None = None, radius_m: float = 120.0) -> tuple[str, float]:
        cands = []
        for eid in self.g.edges:
            d = self._dist_to_edge(x, y, eid)
            if d <= radius_m:
                cands.append((eid, d))
        if not cands:
            best = min(self.g.edges, key=lambda eid: self._dist_to_edge(x, y, eid))
            cands = [(best, self._dist_to_edge(x, y, best))]

        new_logp: dict[str, float] = {}
        for eid, d in cands:
            emit = -0.5 * (d / self.sigma_m) ** 2
            if heading_rad is not None:
                e = self.g.edges[eid]
                x1, y1 = self.g.nodes[e.u]
                x2, y2 = self.g.nodes[e.v]
                eh = math.atan2(y2 - y1, x2 - x1)
                diff = abs(math.atan2(math.sin(heading_rad - eh), math.cos(heading_rad - eh)))
                emit += -0.6 * (diff ** 2)
            if not self._last_logp:
                new_logp[eid] = emit
            else:
                best_tr = -1e9
                e_cur = self.g.edges[eid]
                for peid, plp in self._last_logp.items():
                    pe = self.g.edges[peid]
                    if peid == eid:
                        tr = 0.0
                    elif pe.v == e_cur.u:
                        tr = -0.15
                    else:
                        gap = math.hypot(
                            self.g.nodes[pe.v][0] - self.g.nodes[e_cur.u][0],
                            self.g.nodes[pe.v][1] - self.g.nodes[e_cur.u][1],
                        )
                        tr = -gap / self.beta_m
                    if plp + tr > best_tr:
                        best_tr = plp + tr
                new_logp[eid] = best_tr + emit

        self._last_logp = new_logp
        best_eid = max(new_logp, key=new_logp.get)
        vals = np.array(list(new_logp.values()), dtype=float)
        vals -= vals.max()
        probs = np.exp(vals)
        probs /= max(1e-9, probs.sum())
        conf = float(probs[list(new_logp.keys()).index(best_eid)])
        return best_eid, conf


class EVPerception:
    """Empirical EV detection + confidence score model calibrated to evperc & CARLA E16_D."""

    def __init__(
        self,
        mode: str = "ev_fused_hmm",
        seed: int = 0,
        profiles: dict | None = None,
    ) -> None:
        self.mode = mode
        self.rng = np.random.default_rng(seed)
        self.profiles = profiles if profiles is not None else load_empirical_profiles()
        evp = self.profiles["evperc"]
        if mode == "ev_oracle":
            self.det_rate, self.far, self.lead_m, self.lat_ms = 1.0, 0.0, 120.0, 0.05
        elif mode == "ev_class_only":
            c = evp["class_only"]
            self.det_rate, self.far, self.lead_m, self.lat_ms = float(c["det_rate"]), float(c["far"]), float(c["median_lead_m"]), 67.5
        elif mode == "ev_fused_hmm":
            c = evp["fused"]
            self.det_rate, self.far, self.lead_m, self.lat_ms = float(c["det_rate"]), float(c["far"]), float(c["median_lead_m"]), float(evp["latency_cpu_ms"]["p50"])
        else:
            raise ValueError(f"Unknown EV perception mode: {mode}")

    def detect(self, dist_m: float | None, has_ev: bool, is_degraded: bool = False) -> tuple[bool, float, float]:
        """Return (alarm_raw, posterior_confidence, latency_ms)."""
        if self.mode == "ev_oracle":
            ok = has_ev and dist_m is not None and dist_m <= self.lead_m
            return ok, (1.0 if ok else 0.0), self.lat_ms

        eff_det = self.det_rate * (0.72 if is_degraded else 1.0)
        if has_ev and dist_m is not None and dist_m <= self.lead_m:
            # Frame-level detection likelihood increases as vehicle approaches the camera.
            prox = max(0.3, min(1.0, 1.2 - dist_m / max(1.0, self.lead_m * 1.2)))
            p_hit = min(0.99, eff_det * (0.65 + 0.55 * prox))
            if self.rng.random() < p_hit:
                conf = float(np.clip(self.rng.beta(9.0 if self.mode == "ev_fused_hmm" else 5.5, 1.5), 0.5, 0.999))
                return True, conf, self.lat_ms
            return False, float(self.rng.uniform(0.15, 0.45)), self.lat_ms

        # False positive check (matches empirical FAR scaled per control tick).
        p_fp = self.far * (1.5 if is_degraded else 1.0)
        if self.rng.random() < p_fp:
            # Fused class+flash false alarms tend to have lower posterior confidence than class-only.
            conf = float(self.rng.uniform(0.45, 0.78 if self.mode == "ev_fused_hmm" else 0.92))
            return True, conf, self.lat_ms
        return False, float(self.rng.uniform(0.0, 0.12)), self.lat_ms
