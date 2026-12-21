"""Road-network representations, spanners, synthetic topologies, OSM-cache extraction, and SUMO export."""
from __future__ import annotations

import glob
import heapq
import math
import os
import pickle
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

import networkx as nx
import numpy as np


@dataclass
class EdgeInfo:
    edge_id: str
    u: str
    v: str
    length_m: float
    speed_mps: float = 13.89
    lanes: int = 1
    tier: str = "collector"
    tt_ff_s: float = 0.0
    tt_peak_s: float = 0.0
    peak_ratio: float = 1.0
    congestion_24h: list[float] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.length_m = max(1.0, float(self.length_m))
        self.speed_mps = max(2.0, float(self.speed_mps))
        if self.tt_ff_s <= 0.0:
            self.tt_ff_s = self.length_m / self.speed_mps
        if self.tt_peak_s <= 0.0:
            self.tt_peak_s = self.tt_ff_s * max(1.0, self.peak_ratio)
        if self.peak_ratio <= 0.0:
            self.peak_ratio = self.tt_peak_s / max(self.tt_ff_s, 1e-6)


@dataclass
class RoadGraph:
    name: str
    nodes: dict[str, tuple[float, float]]
    edges: dict[str, EdgeInfo]
    tls_nodes: set[str] = field(default_factory=set)
    origin: str = ""
    dest: str = ""
    source: str = "synthetic"
    diurnal_24h: list[float] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.origin or self.origin not in self.nodes:
            self._auto_endpoints()

    def _auto_endpoints(self) -> None:
        if not self.nodes:
            return
        ids = sorted(self.nodes.keys())
        self.origin = min(ids, key=lambda n: self.nodes[n][0] + self.nodes[n][1])
        self.dest = max(ids, key=lambda n: self.nodes[n][0] + self.nodes[n][1])

    def edge_list(self) -> list[str]:
        return sorted(self.edges.keys())

    def to_digraph(self, weight_attr: str = "tt_ff_s") -> nx.DiGraph:
        dg = nx.DiGraph()
        for n, (x, y) in self.nodes.items():
            dg.add_node(n, x=x, y=y, tls=(n in self.tls_nodes))
        for eid, e in self.edges.items():
            w = float(getattr(e, weight_attr))
            dg.add_edge(e.u, e.v, edge_id=eid, weight=max(1e-3, w), length_m=e.length_m, speed_mps=e.speed_mps)
        return dg

    def incident_edges(self, node: str) -> list[str]:
        return [eid for eid, e in self.edges.items() if e.u == node or e.v == node]

    def incoming_edges(self, node: str) -> list[str]:
        return [eid for eid, e in self.edges.items() if e.v == node]

    def outgoing_edges(self, node: str) -> list[str]:
        return [eid for eid, e in self.edges.items() if e.u == node]

    def edge_line_laplacian(self, weight_by_tier: bool = True) -> tuple[list[str], np.ndarray]:
        """Normalized/weighted edge-adjacency Laplacian (edges sharing a junction are neighbors)."""
        eids = self.edge_list()
        m = len(eids)
        idx = {e: i for i, e in enumerate(eids)}
        by_node: dict[str, list[str]] = {}
        for eid in eids:
            e = self.edges[eid]
            by_node.setdefault(e.u, []).append(eid)
            by_node.setdefault(e.v, []).append(eid)
        adj = np.zeros((m, m), dtype=float)
        for inc in by_node.values():
            for i in range(len(inc)):
                ei = self.edges[inc[i]]
                ii = idx[inc[i]]
                for j in range(i + 1, len(inc)):
                    ej = self.edges[inc[j]]
                    jj = idx[inc[j]]
                    if weight_by_tier:
                        same = 1.0 if ei.tier == ej.tier else 0.35
                        sp = math.exp(-abs(ei.speed_mps - ej.speed_mps) / 10.0)
                        w = same * sp
                    else:
                        w = 1.0
                    adj[ii, jj] += w
                    adj[jj, ii] += w
        deg = adj.sum(axis=1)
        return eids, np.diag(deg) - adj

    def candidate_camera_nodes(self) -> list[str]:
        cands = sorted(n for n in self.tls_nodes if n in self.nodes)
        return cands if cands else sorted(self.nodes.keys())


def _dijkstra_dict(adj: dict[str, list[tuple[str, float, str]]], src: str, dst: str) -> tuple[float, list[str], list[str]]:
    pq: list[tuple[float, str]] = [(0.0, src)]
    dist: dict[str, float] = {src: 0.0}
    prev: dict[str, tuple[str, str]] = {}
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist.get(u, math.inf):
            continue
        if u == dst:
            break
        for v, w, eid in adj.get(u, ()):
            nd = d + w
            if nd < dist.get(v, math.inf):
                dist[v] = nd
                prev[v] = (u, eid)
                heapq.heappush(pq, (nd, v))
    if dst not in dist:
        return math.inf, [], []
    nodes = [dst]
    edges: list[str] = []
    cur = dst
    while cur != src:
        p, eid = prev[cur]
        nodes.append(p)
        edges.append(eid)
        cur = p
    nodes.reverse()
    edges.reverse()
    return dist[dst], nodes, edges


def shortest_path(g: RoadGraph, src: str, dst: str, weights: dict[str, float] | None = None) -> tuple[float, list[str], list[str]]:
    adj: dict[str, list[tuple[str, float, str]]] = {}
    for eid, e in g.edges.items():
        w = float(weights[eid]) if weights is not None else e.tt_ff_s
        adj.setdefault(e.u, []).append((e.v, max(1e-4, w), eid))
    return _dijkstra_dict(adj, src, dst)


def greedy_spanner(g: RoadGraph, stretch: float = 3.0, weights: dict[str, float] | None = None) -> set[str]:
    """Directed greedy t-spanner retaining edges necessary to preserve <= t * w(u, v) stretch."""
    items = [
        (max(1e-4, float(weights[eid]) if weights is not None else e.tt_ff_s), eid, e.u, e.v)
        for eid, e in g.edges.items()
    ]
    items.sort(key=lambda x: (x[0], x[1]))
    adj: dict[str, list[tuple[str, float, str]]] = {}
    kept: set[str] = set()
    for w, eid, u, v in items:
        d, _, _ = _dijkstra_dict(adj, u, v)
        if d > stretch * w:
            kept.add(eid)
            adj.setdefault(u, []).append((v, w, eid))
    return kept


def corridor_route(
    g: RoadGraph,
    src: str | None = None,
    dst: str | None = None,
    mode: str = "shortest",
    stretch: float = 3.0,
) -> tuple[list[str], list[str], float]:
    """Compute corridor path (nodes, edges, free-flow time) under shortest / spanner / congestion_robust."""
    s = src or g.origin
    d = dst or g.dest
    if mode == "shortest":
        t_val, nodes, edges = shortest_path(g, s, d)
    elif mode == "spanner":
        kept = greedy_spanner(g, stretch=stretch)
        w = {eid: e.tt_ff_s for eid, e in g.edges.items() if eid in kept}
        adj: dict[str, list[tuple[str, float, str]]] = {}
        for eid in kept:
            e = g.edges[eid]
            adj.setdefault(e.u, []).append((e.v, w[eid], eid))
        _, nodes, edges = _dijkstra_dict(adj, s, d)
        if not edges:
            _, nodes, edges = shortest_path(g, s, d)
        t_val = sum(g.edges[e].tt_ff_s for e in edges)
    elif mode == "congestion_robust":
        # Minimax-inspired blend of free-flow time and peak congestion exposure.
        w = {eid: 0.45 * e.tt_ff_s + 0.55 * e.tt_peak_s * (1.0 + 0.15 * max(0.0, e.peak_ratio - 1.0)) for eid, e in g.edges.items()}
        _, nodes, edges = shortest_path(g, s, d, weights=w)
        t_val = sum(g.edges[e].tt_ff_s for e in edges)
    else:
        raise ValueError(f"Unknown corridor mode: {mode}")
    return nodes, edges, float(t_val)


def _add_bidir(edges: dict[str, EdgeInfo], u: str, v: str, length_m: float, speed_mps: float = 13.89,
               lanes: int = 1, tier: str = "collector", peak_ratio: float = 1.25) -> None:
    for a, b, sfx in ((u, v, "f"), (v, u, "r")):
        eid = f"{a}__{b}"
        if eid in edges:
            continue
        edges[eid] = EdgeInfo(
            edge_id=eid, u=a, v=b, length_m=length_m, speed_mps=speed_mps,
            lanes=lanes, tier=tier, peak_ratio=peak_ratio,
        )


def build_synthetic_graph(topology: str, block_m: float = 180.0) -> RoadGraph:
    """Create canonical multi-topology synthetic street networks for Stage 1 benchmarking."""
    nodes: dict[str, tuple[float, float]] = {}
    edges: dict[str, EdgeInfo] = {}
    tls: set[str] = set()

    if topology == "grid_5x5":
        nx_c, ny_c = 5, 5
        for i in range(nx_c):
            for j in range(ny_c):
                nid = f"n_{i}_{j}"
                nodes[nid] = (i * block_m, j * block_m)
                if 0 < i < nx_c - 1 and 0 < j < ny_c - 1:
                    tls.add(nid)
                elif i in (0, nx_c - 1) and j not in (0, ny_c - 1) or j in (0, ny_c - 1) and i not in (0, nx_c - 1):
                    tls.add(nid)
        for i in range(nx_c):
            for j in range(ny_c):
                if i + 1 < nx_c:
                    tier = "arterial" if j in (1, 2, 3) else "collector"
                    _add_bidir(edges, f"n_{i}_{j}", f"n_{i+1}_{j}", block_m, 15.0 if tier == "arterial" else 12.5,
                               lanes=2 if tier == "arterial" else 1, tier=tier, peak_ratio=1.35 if j == 2 else 1.2)
                if j + 1 < ny_c:
                    tier = "arterial" if i in (1, 2, 3) else "collector"
                    _add_bidir(edges, f"n_{i}_{j}", f"n_{i}_{j+1}", block_m, 15.0 if tier == "arterial" else 12.5,
                               lanes=2 if tier == "arterial" else 1, tier=tier, peak_ratio=1.35 if i == 2 else 1.2)
        origin, dest = "n_0_0", "n_4_4"

    elif topology == "rect_7x4":
        nx_c, ny_c = 7, 4
        for i in range(nx_c):
            for j in range(ny_c):
                nid = f"n_{i}_{j}"
                nodes[nid] = (i * block_m, j * (block_m * 0.9))
                if not (i in (0, nx_c - 1) and j in (0, ny_c - 1)):
                    tls.add(nid)
        for i in range(nx_c):
            for j in range(ny_c):
                if i + 1 < nx_c:
                    tier = "arterial" if j in (1, 2) else "collector"
                    _add_bidir(edges, f"n_{i}_{j}", f"n_{i+1}_{j}", block_m, 16.0 if tier == "arterial" else 12.0,
                               lanes=2 if tier == "arterial" else 1, tier=tier, peak_ratio=1.5 if j == 1 else 1.2)
                if j + 1 < ny_c:
                    _add_bidir(edges, f"n_{i}_{j}", f"n_{i}_{j+1}", block_m * 0.9, 12.5, lanes=1,
                               tier="collector", peak_ratio=1.25)
        origin, dest = "n_0_1", "n_6_2"

    elif topology == "bottleneck_hub":
        # Two 3x4 sub-districts linked by a pinched central bridge + two detour chords.
        for side, xoff in (("L", 0.0), ("R", 4.2 * block_m)):
            for i in range(3):
                for j in range(4):
                    nid = f"{side}_{i}_{j}"
                    nodes[nid] = (xoff + i * block_m, j * block_m)
                    tls.add(nid)
            for i in range(3):
                for j in range(4):
                    if i + 1 < 3:
                        _add_bidir(edges, f"{side}_{i}_{j}", f"{side}_{i+1}_{j}", block_m, 14.0, lanes=1, tier="collector")
                    if j + 1 < 4:
                        _add_bidir(edges, f"{side}_{i}_{j}", f"{side}_{i}_{j+1}", block_m, 14.0, lanes=1, tier="collector")
        # Central pinched arterial bridge + north/south longer detours.
        _add_bidir(edges, "L_2_1", "R_0_1", 1.9 * block_m, 15.5, lanes=2, tier="arterial", peak_ratio=1.85)
        _add_bidir(edges, "L_2_2", "R_0_2", 1.9 * block_m, 15.5, lanes=2, tier="arterial", peak_ratio=1.75)
        nodes["hub_N"] = (3.1 * block_m, 3.6 * block_m)
        nodes["hub_S"] = (3.1 * block_m, -0.6 * block_m)
        tls.update({"hub_N", "hub_S"})
        _add_bidir(edges, "L_2_3", "hub_N", 1.45 * block_m, 13.0, lanes=1, tier="collector", peak_ratio=1.15)
        _add_bidir(edges, "hub_N", "R_0_3", 1.45 * block_m, 13.0, lanes=1, tier="collector", peak_ratio=1.15)
        _add_bidir(edges, "L_2_0", "hub_S", 1.45 * block_m, 13.0, lanes=1, tier="collector", peak_ratio=1.15)
        _add_bidir(edges, "hub_S", "R_0_0", 1.45 * block_m, 13.0, lanes=1, tier="collector", peak_ratio=1.15)
        origin, dest = "L_0_1", "R_2_2"

    elif topology == "diagonal_grid":
        g = build_synthetic_graph("grid_5x5", block_m=block_m)
        g.name = "diagonal_grid"
        diag_len = math.sqrt(2.0) * block_m
        for k in range(4):
            _add_bidir(g.edges, f"n_{k}_{k}", f"n_{k+1}_{k+1}", diag_len, 16.5, lanes=2, tier="arterial", peak_ratio=1.5)
            _add_bidir(g.edges, f"n_{k}_{4-k}", f"n_{k+1}_{3-k}", diag_len, 16.0, lanes=2, tier="arterial", peak_ratio=1.35)
        g.origin, g.dest = "n_0_0", "n_4_4"
        return g
    else:
        raise ValueError(f"Unknown synthetic topology: {topology}")

    return RoadGraph(
        name=topology, nodes=nodes, edges=edges, tls_nodes=tls,
        origin=origin, dest=dest, source="synthetic",
    )


def find_local_city_caches(city: str, cache_dirs: Sequence[str]) -> list[Path]:
    matches: list[Path] = []
    for d in cache_dirs:
        p = Path(os.path.expanduser(d))
        if not p.is_dir():
            continue
        matches.extend(Path(x) for x in glob.glob(str(p / f"{city}_*.pkl")))
    # Prefer version-2 caches with compact radius (~1500m) for fast tractable subgraphs.
    def _rank(fp: Path) -> tuple[int, int]:
        meta_p = fp.with_name(fp.name.replace(".pkl", ".meta.json"))
        if not meta_p.exists():
            return (1, fp.stat().st_size)
        import json
        try:
            m = json.loads(meta_p.read_text(encoding="utf-8"))
            v = int(m.get("cache_format_version", 1))
            n = int(m.get("nodes", 99999))
            return (0 if v >= 2 else 1, abs(n - 2000))
        except Exception:
            return (1, fp.stat().st_size)
    return sorted(set(matches), key=_rank)


def _latlon_to_xy(nodes: dict[object, tuple[float, float]]) -> dict[object, tuple[float, float]]:
    lons = [xy[0] for xy in nodes.values()]
    lats = [xy[1] for xy in nodes.values()]
    lon0, lat0 = float(np.mean(lons)), float(np.mean(lats))
    cos_lat = math.cos(math.radians(lat0))
    return {
        k: ((xy[0] - lon0) * 111320.0 * cos_lat, (xy[1] - lat0) * 111320.0)
        for k, xy in nodes.items()
    }


def _contract_degree2(dg: nx.DiGraph) -> nx.DiGraph:
    """Contract pass-through degree-2 nodes into intersection-to-intersection edges."""
    out = dg.copy()
    changed = True
    while changed:
        changed = False
        for n in list(out.nodes()):
            nbrs = set(out.predecessors(n)) | set(out.successors(n))
            if len(nbrs) != 2:
                continue
            a, b = list(nbrs)
            if a == b:
                continue
            # Contract only clean chains (either a->n->b or b->n->a) that preserve lengths.
            ok = False
            for u, v in ((a, b), (b, a)):
                if out.has_edge(u, n) and out.has_edge(n, v) and not out.has_edge(u, v):
                    e1, e2 = out[u][n], out[n][v]
                    l_tot = float(e1.get("length", 50.0)) + float(e2.get("length", 50.0))
                    if l_tot <= 1200.0:
                        t_ff = float(e1.get("free_flow", 4.0)) + float(e2.get("free_flow", 4.0))
                        t_pk = float(e1.get("w_max", t_ff)) + float(e2.get("w_max", t_ff))
                        c1 = e1.get("congestion", [])
                        c2 = e2.get("congestion", [])
                        cong = [(x + y) * 0.5 for x, y in zip(c1, c2)] if len(c1) == 24 and len(c2) == 24 else (c1 or c2)
                        out.add_edge(
                            u, v, length=l_tot,
                            v_ff=(l_tot / max(t_ff, 0.5)) * 3.6,
                            free_flow=t_ff, w_max=t_pk,
                            tier=e1.get("tier", "collector"),
                            highway=e1.get("highway", "secondary"),
                            congestion=cong,
                        )
                        ok = True
            if ok and out.has_node(n):
                # Drop only if both directions contracted or single direction had no cross link.
                rem_u = set(out.predecessors(n)) | set(out.successors(n))
                if rem_u <= {a, b}:
                    if (out.has_edge(a, n) and out.has_edge(n, b) and not out.has_edge(a, b)) or (
                        out.has_edge(b, n) and out.has_edge(n, a) and not out.has_edge(b, a)
                    ):
                        continue
                    out.remove_node(n)
                    changed = True
    return out


def load_osm_cache_subgraph(
    city: str,
    cache_dirs: Sequence[str],
    target_nodes: int = 30,
    max_tls: int = 24,
    hour: int = 17,
) -> RoadGraph | None:
    """Extract a compact, strongly connected signalizable urban core from a cached OSM DiGraph."""
    files = find_local_city_caches(city, cache_dirs)
    if not files:
        return None
    with open(files[0], "rb") as fh:
        raw = pickle.load(fh)
    if not isinstance(raw, nx.DiGraph) or raw.number_of_nodes() < 10:
        return None

    sccs = sorted(nx.strongly_connected_components(raw), key=len, reverse=True)
    core = raw.subgraph(sccs[0]).copy()
    # Focus on arterial/collector skeleton when rich enough to preserve urban morphology.
    art_edges = [
        (u, v) for u, v, d in core.edges(data=True)
        if str(d.get("tier", "")).lower() in ("motorway", "trunk", "primary", "secondary", "arterial", "collector")
        or any(k in str(d.get("highway", "")).lower() for k in ("motorway", "trunk", "primary", "secondary", "tertiary"))
    ]
    if len(art_edges) >= target_nodes * 4:
        skel = core.edge_subgraph(art_edges).copy()
        ss = sorted(nx.strongly_connected_components(skel), key=len, reverse=True)
        if len(ss[0]) >= max(40, target_nodes * 2):
            core = skel.subgraph(ss[0]).copy()

    # Contract degree-2 chains before selecting a compact urban district.
    core_c = _contract_degree2(core)
    sccs = sorted(nx.strongly_connected_components(core_c), key=len, reverse=True)
    if len(sccs[0]) >= target_nodes:
        core = core_c.subgraph(sccs[0]).copy()
    else:
        sccs = sorted(nx.strongly_connected_components(core), key=len, reverse=True)
        core = core.subgraph(sccs[0]).copy()

    # Pick central high-degree seed node near geometric centroid.
    xs = [float(d.get("x", 0.0)) for _, d in core.nodes(data=True)]
    ys = [float(d.get("y", 0.0)) for _, d in core.nodes(data=True)]
    cx, cy = float(np.mean(xs)), float(np.mean(ys))
    seed = min(
        core.nodes(),
        key=lambda n: ((float(core.nodes[n].get("x", cx)) - cx) ** 2 + (float(core.nodes[n].get("y", cy)) - cy) ** 2)
        / max(1, core.in_degree(n) + core.out_degree(n)),
    )
    und = core.to_undirected()
    selected: list[object] = []
    seen: set[object] = {seed}
    q = [seed]
    while q and len(selected) < max(target_nodes * 2, 48):
        u = q.pop(0)
        selected.append(u)
        nbrs = sorted(
            und.neighbors(u),
            key=lambda v: -(core.in_degree(v) + core.out_degree(v)),
        )
        for v in nbrs:
            if v not in seen:
                seen.add(v)
                q.append(v)

    sub = core.subgraph(selected).copy()
    sccs = sorted(nx.strongly_connected_components(sub), key=len, reverse=True)
    sub = sub.subgraph(sccs[0]).copy()
    if sub.number_of_nodes() < 6:
        return None

    ll = {n: (float(d.get("x", 0.0)), float(d.get("y", 0.0))) for n, d in sub.nodes(data=True)}
    xy = _latlon_to_xy(ll)

    # Deduplicate ultra-close intersection pairs (<25 m) so netconvert stays clean.
    remap: dict[object, object] = {}
    kept_xy: dict[str, tuple[float, float]] = {}
    id_map: dict[object, str] = {}
    for n in sorted(sub.nodes(), key=lambda z: -(sub.in_degree(z) + sub.out_degree(z))):
        px, py = xy[n]
        merged = None
        for kn, (kx, ky) in kept_xy.items():
            if math.hypot(px - kx, py - ky) < 28.0:
                merged = kn
                break
        if merged is not None:
            id_map[n] = merged
        else:
            nid = f"n_{len(kept_xy)}"
            kept_xy[nid] = (px, py)
            id_map[n] = nid
            remap[n] = nid

    edges: dict[str, EdgeInfo] = {}
    diurnal_acc: list[np.ndarray] = []
    for u, v, d in sub.edges(data=True):
        nu, nv = id_map[u], id_map[v]
        if nu == nv:
            continue
        eid = f"{nu}__{nv}"
        if eid in edges:
            continue
        eucl = math.hypot(kept_xy[nu][0] - kept_xy[nv][0], kept_xy[nu][1] - kept_xy[nv][1])
        length_m = max(30.0, eucl, float(d.get("length", eucl)))
        v_ff = float(d.get("v_ff", 45.0))
        speed_mps = max(5.0, min(22.0, v_ff / 3.6))
        tier = str(d.get("tier", "collector")).lower()
        hw = str(d.get("highway", "")).lower()
        lanes = 2 if tier in ("arterial", "primary", "trunk", "motorway") or "primary" in hw else 1
        tt_ff = float(d.get("free_flow", length_m / speed_mps))
        tt_list = d.get("tt", [])
        if isinstance(tt_list, (list, tuple)) and len(tt_list) == 24:
            tt_pk = float(tt_list[hour % 24])
        else:
            tt_pk = float(d.get("w_max", tt_ff * 1.25))
        cong = d.get("congestion", [])
        c_vec = [float(x) for x in cong] if isinstance(cong, (list, tuple)) and len(cong) == 24 else []
        if c_vec:
            diurnal_acc.append(np.array(c_vec, dtype=float))
        edges[eid] = EdgeInfo(
            edge_id=eid, u=nu, v=nv, length_m=length_m, speed_mps=speed_mps,
            lanes=lanes, tier="arterial" if lanes >= 2 else "collector",
            tt_ff_s=max(1.5, tt_ff), tt_peak_s=max(tt_ff, tt_pk),
            peak_ratio=max(1.0, tt_pk / max(tt_ff, 1e-6)),
            congestion_24h=c_vec,
        )

    # Keep largest SCC after dedup.
    dg = nx.DiGraph()
    dg.add_nodes_from(kept_xy.keys())
    for e in edges.values():
        dg.add_edge(e.u, e.v)
    final_nodes = max(nx.strongly_connected_components(dg), key=len)
    kept_xy = {k: v for k, v in kept_xy.items() if k in final_nodes}
    edges = {eid: e for eid, e in edges.items() if e.u in final_nodes and e.v in final_nodes}

    # Pick highest-degree intersections as signalized junctions (capped at max_tls).
    deg = {n: 0 for n in kept_xy}
    for e in edges.values():
        deg[e.u] += 1
        deg[e.v] += 1
    tls_cands = sorted(kept_xy.keys(), key=lambda n: (-deg[n], n))
    tls = {n for n in tls_cands if deg[n] >= 4}
    if len(tls) > max_tls:
        tls = set(tls_cands[:max_tls])
    if len(tls) < min(4, len(kept_xy)):
        tls = set(tls_cands[:min(max_tls, len(kept_xy))])

    # Select origin/dest maximizing shortest-path travel time across the district.
    ug = dg.subgraph(final_nodes).to_undirected()
    n0 = sorted(kept_xy.keys())[0]
    d1 = nx.single_source_shortest_path_length(ug, n0)
    origin = max(d1, key=d1.get)
    d2 = nx.single_source_shortest_path_length(ug, origin)
    dest = max(d2, key=d2.get)

    diurnal = np.mean(diurnal_acc, axis=0).tolist() if diurnal_acc else []
    return RoadGraph(
        name=city, nodes=kept_xy, edges=edges, tls_nodes=tls,
        origin=origin, dest=dest, source=f"osm_cache:{files[0].name}", diurnal_24h=diurnal,
    )


def export_sumo_net(g: RoadGraph, out_net_path: str | Path) -> Path:
    """Compile a RoadGraph into a SUMO .net.xml via netconvert."""
    out = Path(out_net_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    nod_p = out.with_suffix(".nod.xml")
    edg_p = out.with_suffix(".edg.xml")

    nod_lines = ['<nodes>']
    for nid, (x, y) in sorted(g.nodes.items()):
        ntype = "traffic_light" if nid in g.tls_nodes else "priority"
        nod_lines.append(f'  <node id="{nid}" x="{x:.2f}" y="{y:.2f}" type="{ntype}"/>')
    nod_lines.append('</nodes>')
    nod_p.write_text("\n".join(nod_lines) + "\n", encoding="utf-8")

    edg_lines = ['<edges>']
    for eid, e in sorted(g.edges.items()):
        edg_lines.append(
            f'  <edge id="{eid}" from="{e.u}" to="{e.v}" numLanes="{e.lanes}" speed="{e.speed_mps:.2f}"/>'
        )
    edg_lines.append('</edges>')
    edg_p.write_text("\n".join(edg_lines) + "\n", encoding="utf-8")

    cmd = [
        "netconvert",
        "--node-files", str(nod_p),
        "--edge-files", str(edg_p),
        "--output-file", str(out),
        "--no-turnarounds", "false",
        "--tls.default-type", "static",
        "--tls.cycle.time", "60",
        "--no-warnings", "true",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0 or not out.exists():
        raise RuntimeError(f"netconvert failed for {g.name}: {res.stderr.strip()}")
    return out


def net_to_roadgraph(net_path: str | Path, ref: RoadGraph | None = None) -> RoadGraph:
    """Parse a compiled SUMO .net.xml as the single source of truth for topology & edge IDs."""
    import sumolib

    net = sumolib.net.readNet(str(net_path))
    nodes: dict[str, tuple[float, float]] = {}
    tls: set[str] = set()
    for n in net.getNodes():
        nid = str(n.getID())
        x, y = n.getCoord()
        nodes[nid] = (float(x), float(y))
        if n.getType() in ("traffic_light", "traffic_light_unregulated", "traffic_light_right_on_red"):
            tls.add(nid)
    edges: dict[str, EdgeInfo] = {}
    for e in net.getEdges(withInternal=False):
        eid = str(e.getID())
        u = str(e.getFromNode().getID())
        v = str(e.getToNode().getID())
        ref_e = ref.edges.get(eid) if ref is not None else None
        edges[eid] = EdgeInfo(
            edge_id=eid, u=u, v=v,
            length_m=float(e.getLength()),
            speed_mps=float(e.getSpeed()),
            lanes=int(e.getLaneNumber()),
            tier=ref_e.tier if ref_e else ("arterial" if e.getLaneNumber() >= 2 else "collector"),
            peak_ratio=ref_e.peak_ratio if ref_e else 1.25,
            congestion_24h=list(ref_e.congestion_24h) if ref_e else [],
        )
    origin = ref.origin if ref and ref.origin in nodes else ""
    dest = ref.dest if ref and ref.dest in nodes else ""
    return RoadGraph(
        name=ref.name if ref else Path(net_path).stem,
        nodes=nodes, edges=edges, tls_nodes=tls, origin=origin, dest=dest,
        source=ref.source if ref else str(net_path),
        diurnal_24h=list(ref.diurnal_24h) if ref else [],
    )
