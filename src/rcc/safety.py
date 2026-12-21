"""Strict SafetyShell wrapper enforcing zero phase jumps, min/max green, yellow + all-red clearance,
and watchdog failover under controller exceptions or deadline stalls."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np


@dataclass
class TLSMeta:
    tl_id: str
    green_phases: list[int]
    states: list[str]


@dataclass
class SafetyMetrics:
    failovers: int = 0
    exceptions: int = 0
    deadline_misses: int = 0
    phase_jumps: int = 0
    short_yellows: int = 0
    short_greens: int = 0
    switches: int = 0


def build_yellow_state(from_state: str, to_state: str) -> str:
    chars = []
    for a, b in zip(from_state, to_state):
        if a in "Gg" and b not in "Gg":
            chars.append("y")
        elif a in "Gg" and b in "Gg":
            chars.append(a)
        else:
            chars.append("r")
    return "".join(chars)


def build_all_red_state(state: str) -> str:
    return "r" * len(state)


@dataclass
class _TLSState:
    active_green: int
    mode: str = "green"  # "green" | "yellow" | "all_red"
    target_green: int = 0
    elapsed_s: float = 0.0
    yellow_state: str = ""
    all_red_state: str = ""


class SafetyShell:
    """Strict transition & deadline supervisor guaranteeing safe signal actuation."""

    def __init__(
        self,
        metas: dict[str, TLSMeta],
        min_green_s: float = 6.0,
        max_green_s: float = 40.0,
        yellow_s: float = 3.0,
        all_red_s: float = 2.0,
        deadline_ms: float = 150.0,
        strict: bool = True,
        p_exc: float = 0.0,
        p_slow: float = 0.0,
        slow_ms: float = 300.0,
        seed: int = 0,
    ) -> None:
        self.metas = metas
        self.min_green_s = float(min_green_s)
        self.max_green_s = float(max_green_s)
        self.yellow_s = float(yellow_s)
        self.all_red_s = float(all_red_s)
        self.deadline_ms = float(deadline_ms)
        self.strict = bool(strict)
        self.p_exc = float(p_exc)
        self.p_slow = float(p_slow)
        self.slow_ms = float(slow_ms)
        self.rng = np.random.default_rng(seed)
        self.metrics = SafetyMetrics()
        self._st: dict[str, _TLSState] = {
            tl: _TLSState(active_green=m.green_phases[0], target_green=m.green_phases[0])
            for tl, m in metas.items()
            if m.green_phases
        }

    def current_green(self, tl_id: str) -> int:
        return self._st[tl_id].active_green

    def elapsed(self, tl_id: str) -> float:
        return self._st[tl_id].elapsed_s

    def in_clearance(self, tl_id: str) -> bool:
        return self._st[tl_id].mode != "green"

    def _next_cyclic(self, tl_id: str, cur: int) -> int:
        gp = self.metas[tl_id].green_phases
        i = gp.index(cur) if cur in gp else 0
        return gp[(i + 1) % len(gp)]

    def step(
        self,
        tl_id: str,
        dt_s: float,
        propose_fn: Callable[[], int],
        override_green: int | None = None,
    ) -> tuple[str, int, bool]:
        """Advance state machine by dt_s and return (ryg_state_str, active_green_idx, switched)."""
        st = self._st[tl_id]
        meta = self.metas[tl_id]
        st.elapsed_s += dt_s

        if st.mode == "yellow":
            if st.elapsed_s >= self.yellow_s - 1e-6:
                if self.all_red_s > 0.0:
                    st.mode = "all_red"
                    st.elapsed_s = 0.0
                    return st.all_red_state, st.active_green, False
                st.mode = "green"
                st.active_green = st.target_green
                st.elapsed_s = 0.0
                return meta.states[st.active_green], st.active_green, True
            return st.yellow_state, st.active_green, False

        if st.mode == "all_red":
            if st.elapsed_s >= self.all_red_s - 1e-6:
                st.mode = "green"
                st.active_green = st.target_green
                st.elapsed_s = 0.0
                return meta.states[st.active_green], st.active_green, True
            return st.all_red_state, st.active_green, False

        # Currently in a green phase: invoke controller under fault/deadline watchdog.
        desired = st.active_green
        failed = False
        if override_green is not None and override_green in meta.green_phases:
            desired = override_green
        else:
            t0 = time.perf_counter()
            try:
                if self.p_exc > 0.0 and self.rng.random() < self.p_exc:
                    raise RuntimeError("injected controller fault")
                if self.p_slow > 0.0 and self.rng.random() < self.p_slow:
                    # Virtual stall time check without sleeping wall clock unnecessarily.
                    if self.slow_ms > self.deadline_ms:
                        self.metrics.deadline_misses += 1
                        raise TimeoutError("injected deadline stall")
                desired = int(propose_fn())
                dt_ms = (time.perf_counter() - t0) * 1000.0
                if dt_ms > self.deadline_ms:
                    self.metrics.deadline_misses += 1
                    failed = True
            except TimeoutError:
                failed = True
            except Exception:
                self.metrics.exceptions += 1
                failed = True

        if failed:
            self.metrics.failovers += 1
            if st.elapsed_s >= self.max_green_s:
                desired = self._next_cyclic(tl_id, st.active_green)
            else:
                desired = st.active_green

        if desired not in meta.green_phases:
            desired = st.active_green

        # Enforce max_green cap (anti-starvation) unless explicit emergency hold already below 2*max_green.
        if override_green is None and st.elapsed_s >= self.max_green_s and desired == st.active_green:
            desired = self._next_cyclic(tl_id, st.active_green)

        if desired != st.active_green:
            if self.strict:
                if st.elapsed_s < self.min_green_s - 1e-6:
                    # Defer transition until min_green expires (guarantees 0 short greens).
                    return meta.states[st.active_green], st.active_green, False
                s_from = meta.states[st.active_green]
                s_to = meta.states[desired]
                st.yellow_state = build_yellow_state(s_from, s_to)
                st.all_red_state = build_all_red_state(s_from)
                st.target_green = desired
                st.mode = "yellow"
                st.elapsed_s = 0.0
                self.metrics.switches += 1
                return st.yellow_state, st.active_green, False
            else:
                # Non-strict reference mode records violations (mirrors T3 baseline comparison).
                if st.elapsed_s < self.min_green_s - 1e-6:
                    self.metrics.short_greens += 1
                if self.yellow_s < 3.0 - 1e-6:
                    self.metrics.short_yellows += 1
                self.metrics.phase_jumps += 1
                st.active_green = desired
                st.elapsed_s = 0.0
                self.metrics.switches += 1
                return meta.states[st.active_green], st.active_green, True

        return meta.states[st.active_green], st.active_green, False
