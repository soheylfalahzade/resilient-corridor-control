"""Unified signal controller suite (9 controllers + EV preemption policies) with zero-bias benchmarking."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from rcc.estimation import occlusion_correction_gain

CONTROLLERS = (
    "fixed",
    "actuated",
    "va_g",
    "maxpressure",
    "mp_aware",
    "mp_bias_aware",
    "mp_oaqe_aware",
    "mp_tomo_aware",
    "fuzzy_sugeno",
)


@dataclass
class PhaseObs:
    phase_idx: int
    q_in_obs: float
    q_out_obs: float
    q_in_prior: float
    q_out_prior: float
    q_in_tomo: float
    q_out_tomo: float
    r_in: float
    r_out: float
    cap_in: float
    cap_out: float
    is_covered_in: bool
    is_covered_out: bool
    id_ratio_in: float = 1.0
    id_ratio_out: float = 1.0
    arrivals_in: float = 0.0
    halting_in: float = 0.0


@dataclass
class JunctionInput:
    tl_id: str
    t_s: float
    current_phase: int
    elapsed_s: float
    min_green_s: float
    max_green_s: float
    phases: list[PhaseObs]
    s_rec_cal: float = 1.0
    b_over_cal: float = 0.0


def _spillback_risk(q_dn: float, cap_dn: float, low: float = 0.55, high: float = 0.85) -> float:
    occ = q_dn / max(1.0, cap_dn)
    if occ <= low:
        return 0.0
    if occ >= high:
        return 1.0
    return (occ - low) / (high - low)


def _sugeno_green(q_serve: float, q_comp: float, g_min: float, g_max: float) -> float:
    """Four-rule Sugeno fuzzy green-split controller matching pacc's comparator."""
    def high(q: float) -> float:
        return max(0.0, min(1.0, (q - 2.0) / 10.0))

    hs, hc = high(q_serve), high(q_comp)
    w_ll = (1.0 - hs) * (1.0 - hc)
    w_lh = (1.0 - hs) * hc
    w_hl = hs * (1.0 - hc)
    w_hh = hs * hc
    g_mid = 0.5 * (g_min + g_max)
    num = w_ll * (g_min + 2.0) + w_lh * g_min + w_hl * g_max + w_hh * g_mid
    den = max(1e-6, w_ll + w_lh + w_hl + w_hh)
    return float(max(g_min, min(g_max, num / den)))


def _effective_q(
    q_obs: float,
    q_prior: float,
    q_tomo: float,
    rel: float,
    cap: float,
    covered: bool,
    mode: str,
    s_rec: float = 1.0,
    b_over: float = 0.0,
    id_ratio: float = 1.0,
) -> float:
    cap = max(1.0, cap)
    if not covered:
        return float(max(0.0, min(cap, q_tomo if mode == "mp_tomo_aware" else q_prior)))

    r = max(0.0, min(1.0, rel))
    if mode == "maxpressure":
        return float(max(0.0, min(cap, q_obs)))

    if mode == "mp_aware":
        return float(max(0.0, min(cap, r * q_obs + (1.0 - r) * q_prior)))

    if mode == "mp_oaqe_aware":
        gain = occlusion_correction_gain(q_obs)
        q_corr = q_obs * gain
        return float(max(0.0, min(cap, r * q_corr + (1.0 - r) * q_prior)))

    if mode in ("mp_bias_aware", "mp_tomo_aware"):
        # Two-sided correction: handles BOTH ClearNoon ID-fragmentation overcount AND fog undercount.
        id_damp = 1.0 / max(1.0, 1.0 + 0.35 * max(0.0, id_ratio - 1.25))
        q_raw_adj = q_obs * id_damp if r >= 0.78 else (q_obs - b_over * 0.25) / max(0.45, s_rec)
        if mode == "mp_tomo_aware":
            q_raw_adj *= occlusion_correction_gain(max(0.0, q_raw_adj))
        q_raw_adj = max(0.0, min(cap, q_raw_adj))
        base_prior = 0.65 * q_prior + 0.35 * q_tomo if mode == "mp_tomo_aware" else q_prior
        return float(max(0.0, min(cap, r * q_raw_adj + (1.0 - r) * base_prior)))

    return float(max(0.0, min(cap, q_obs)))


@dataclass
class BaseController:
    name: str
    fixed_green_s: float = 20.0
    passage_s: float = 3.0
    spill_beta: float = 0.65
    switch_margin: float = 1.0
    _gap_timer: dict[str, float] = field(default_factory=dict)

    def decide(self, inp: JunctionInput, dt_s: float = 1.0) -> int:
        if not inp.phases:
            return inp.current_phase
        cur = next((p for p in inp.phases if p.phase_idx == inp.current_phase), inp.phases[0])
        p_ids = [p.phase_idx for p in inp.phases]

        if self.name in ("fixed", "actuated"):
            if inp.elapsed_s >= self.fixed_green_s:
                i = p_ids.index(cur.phase_idx)
                return p_ids[(i + 1) % len(p_ids)]
            return cur.phase_idx

        if self.name == "fuzzy_sugeno":
            q_s = cur.r_in * cur.q_in_obs + (1.0 - cur.r_in) * cur.q_in_prior
            comps = [p.r_in * p.q_in_obs + (1.0 - p.r_in) * p.q_in_prior for p in inp.phases if p.phase_idx != cur.phase_idx]
            q_c = max(comps) if comps else 0.0
            g_set = _sugeno_green(q_s, q_c, inp.min_green_s, inp.max_green_s)
            if inp.elapsed_s >= g_set:
                best = max(inp.phases, key=lambda p: (p.r_in * p.q_in_obs + (1.0 - p.r_in) * p.q_in_prior, p.phase_idx))
                if best.phase_idx != cur.phase_idx:
                    return best.phase_idx
                i = p_ids.index(cur.phase_idx)
                return p_ids[(i + 1) % len(p_ids)]
            return cur.phase_idx

        if self.name == "va_g":
            # Port of phase2_bridge variable-action gap-out adaptive logic.
            active_flow = cur.arrivals_in > 0.0 or cur.halting_in > 0.5 or cur.q_in_obs >= 1.5
            gt = self._gap_timer.get(inp.tl_id, 0.0)
            gt = 0.0 if active_flow else gt + dt_s
            self._gap_timer[inp.tl_id] = gt
            if inp.elapsed_s < inp.min_green_s:
                return cur.phase_idx
            comp = [p for p in inp.phases if p.phase_idx != cur.phase_idx]
            best_c = max(comp, key=lambda p: p.q_in_obs if p.is_covered_in else p.q_in_prior) if comp else cur
            if (gt >= self.passage_s and (best_c.q_in_obs if best_c.is_covered_in else best_c.q_in_prior) >= 0.5) or inp.elapsed_s >= inp.max_green_s:
                self._gap_timer[inp.tl_id] = 0.0
                return best_c.phase_idx
            return cur.phase_idx

        if self.name in ("maxpressure", "mp_aware", "mp_bias_aware", "mp_oaqe_aware", "mp_tomo_aware"):
            if inp.elapsed_s < inp.min_green_s:
                return cur.phase_idx
            use_spill = self.name in ("mp_bias_aware", "mp_oaqe_aware", "mp_tomo_aware")
            scores: dict[int, float] = {}
            for p in inp.phases:
                qi = _effective_q(
                    p.q_in_obs, p.q_in_prior, p.q_in_tomo, p.r_in, p.cap_in, p.is_covered_in,
                    self.name, inp.s_rec_cal, inp.b_over_cal, p.id_ratio_in,
                )
                qo = _effective_q(
                    p.q_out_obs, p.q_out_prior, p.q_out_tomo, p.r_out, p.cap_out, p.is_covered_out,
                    self.name, inp.s_rec_cal, inp.b_over_cal, p.id_ratio_out,
                )
                pen = (1.0 + self.spill_beta * _spillback_risk(qo, p.cap_out)) if use_spill else 1.0
                scores[p.phase_idx] = qi - qo * pen

            best_p = max(scores, key=lambda k: (scores[k], k == cur.phase_idx))
            cur_s = scores[cur.phase_idx]
            if best_p != cur.phase_idx and (scores[best_p] > cur_s + self.switch_margin or inp.elapsed_s >= inp.max_green_s):
                return best_p
            return cur.phase_idx

        raise ValueError(f"Unknown controller: {self.name}")


@dataclass
class PreemptionPolicy:
    mode: str = "confidence_gated_preempt"
    conf_thr: float = 0.80
    n_confirm: int = 2
    max_preempt_s: float = 22.0
    spill_block_occ: float = 0.90
    _streak: dict[str, int] = field(default_factory=dict)
    _held_s: dict[str, float] = field(default_factory=dict)

    def should_preempt(
        self,
        tl_id: str,
        raw_alarm: bool,
        conf: float,
        dt_s: float = 1.0,
        dn_occ: float = 0.0,
    ) -> tuple[bool, bool]:
        """Return (preempt_active, is_active_hold_capped)."""
        if self.mode == "none":
            return False, False
        if self.mode == "hard_preempt":
            if raw_alarm:
                h = self._held_s.get(tl_id, 0.0) + dt_s
                self._held_s[tl_id] = h
                return h <= self.max_preempt_s * 1.5, False
            self._held_s[tl_id] = 0.0
            return False, False
        if self.mode == "confidence_gated_preempt":
            # Prevent false-alarm corridor lock AND avoid flushing EV into completely jammed exit link.
            if raw_alarm and conf >= self.conf_thr and dn_occ < self.spill_block_occ:
                self._streak[tl_id] = self._streak.get(tl_id, 0) + 1
            else:
                self._streak[tl_id] = 0
                self._held_s[tl_id] = 0.0
            if self._streak[tl_id] >= self.n_confirm:
                h = self._held_s.get(tl_id, 0.0) + dt_s
                self._held_s[tl_id] = h
                if h <= self.max_preempt_s:
                    return True, False
                return False, True
            return False, False
        raise ValueError(f"Unknown preemption mode: {self.mode}")


def make_controller(name: str, min_green_s: float = 6.0, max_green_s: float = 40.0) -> BaseController:
    if name not in CONTROLLERS:
        raise ValueError(f"Unknown controller '{name}'. Valid: {CONTROLLERS}")
    return BaseController(name=name, fixed_green_s=min(22.0, max(min_green_s + 4.0, 18.0)))
