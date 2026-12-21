"""Deterministic SUMO route and EV demand generator (works identically on synthetic and real-OSM nets)."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Sequence

import numpy as np

from rcc.graph import RoadGraph, shortest_path


def load_diurnal_multiplier(
    g: RoadGraph,
    csv_paths: Sequence[str] = (),
) -> list[float]:
    """Build normalized 24-hour demand profile from OSM graph congestion or optional real city CSV."""
    if g.diurnal_24h and len(g.diurnal_24h) == 24:
        arr = np.array(g.diurnal_24h, dtype=float)
        m = float(np.mean(arr))
        if m > 1e-6:
            return (0.6 + 0.8 * arr / max(float(np.max(arr)), 1e-6)).tolist()
    for p_str in csv_paths:
        p = Path(os.path.expanduser(p_str))
        if not p.is_file():
            continue
        try:
            import pandas as pd
            df = pd.read_csv(p, nrows=24)
            num = df.select_dtypes(include=["number"])
            if not num.empty and len(num) >= 12:
                vals = num.iloc[:, 0].to_numpy(dtype=float)
                if np.nanmax(vals) > 0:
                    vals = np.nan_to_num(vals, nan=float(np.nanmedian(vals)))
                    return (0.65 + 0.7 * vals / float(np.max(vals))).tolist()
        except Exception:
            continue
    return [1.0] * 24


def generate_routes_xml(
    g: RoadGraph,
    out_rou: str | Path,
    seed: int,
    corridor_edges: Sequence[str],
    demand_end_s: float = 720.0,
    bg_period_s: float = 3.8,
    corridor_vph: float = 750.0,
    ev_depart_s: float | None = 240.0,
    peak_hour: int = 17,
) -> Path:
    """Write valid connected background trips, corridor flow, and optional EV trip."""
    out = Path(out_rou)
    out.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    # Precompute valid node-pair shortest paths via adjacency dictionary.
    nodes = sorted(g.nodes.keys())
    adj: dict[str, list[tuple[str, float, str]]] = {}
    for eid, e in g.edges.items():
        adj.setdefault(e.u, []).append((e.v, e.tt_ff_s, eid))

    # Cache shortest paths from sampled fringe/all origins for fast generation.
    fringe = sorted(nodes, key=lambda n: abs(g.nodes[n][0]) + abs(g.nodes[n][1]), reverse=True)
    pool = fringe[: max(4, min(len(fringe), 16))]
    path_cache: dict[tuple[str, str], list[str]] = {}

    def _get_path(u: str, v: str) -> list[str]:
        if u == v:
            return []
        key = (u, v)
        if key not in path_cache:
            _, _, edges = shortest_path(g, u, v)
            path_cache[key] = edges
        return path_cache[key]

    diurnal = load_diurnal_multiplier(g)
    scale = float(diurnal[peak_hour % 24]) if len(diurnal) == 24 else 1.0
    eff_period = max(1.2, bg_period_s / max(0.7, min(1.4, scale)))

    trips: list[tuple[float, str, str, list[str]]] = []
    t = 0.0
    vid = 0
    while t < demand_end_s:
        for _ in range(8):
            u = str(rng.choice(pool if rng.random() < 0.7 else nodes))
            v = str(rng.choice(nodes))
            edges = _get_path(u, v)
            if len(edges) >= 2:
                trips.append((t, f"bg_{vid}", "car", edges))
                vid += 1
                break
        t += float(rng.exponential(eff_period))

    if corridor_edges and corridor_vph > 0.0:
        c_list = list(corridor_edges)
        step_c = 3600.0 / corridor_vph
        tc = 1.0
        cid = 0
        while tc < demand_end_s:
            trips.append((tc, f"cor_{cid}", "car", c_list))
            cid += 1
            tc += max(1.2, float(rng.normal(step_c, 0.2 * step_c)))

    if ev_depart_s is not None and corridor_edges:
        trips.append((float(ev_depart_s), "ev_0", "emergency", list(corridor_edges)))

    trips.sort(key=lambda x: (x[0], x[1]))
    lines = [
        "<routes>",
        '  <vType id="car" accel="2.6" decel="4.5" length="4.8" minGap="2.2" maxSpeed="16.67" sigma="0.5"/>',
        '  <vType id="emergency" vClass="emergency" accel="3.4" decel="5.0" length="5.5" minGap="1.8" maxSpeed="20.0" speedFactor="1.25" guiShape="emergency" color="1,0,0"/>',
    ]
    for dep, veh_id, vtype, edges in trips:
        lines.append(f'  <vehicle id="{veh_id}" type="{vtype}" depart="{dep:.2f}" departLane="best" departSpeed="max">')
        lines.append(f'    <route edges="{" ".join(edges)}"/>')
        lines.append("  </vehicle>")
    lines.append("</routes>")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out
