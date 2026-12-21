"""Read-only bridge importing frozen E16 ByteTrack metrics and live E17/E18 CARLA artifacts."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from rcc.perception import load_empirical_profiles


def _parse_e16_d(report_path: Path) -> dict[str, dict[str, float]]:
    if not report_path.is_file():
        return {}
    text = report_path.read_text(encoding="utf-8", errors="ignore")
    cells: dict[str, dict[str, float]] = {}
    cur = None
    for line in text.splitlines():
        m = re.match(r"^##\s+(light|busy)\s*/\s*(ClearNoon|Fog)", line.strip())
        if m:
            cur = f"{m.group(1)}_{m.group(2)}"
            cells[cur] = {}
            continue
        if cur is None:
            continue
        m_lat = re.search(r"tracker call \(ms\): p99 ([\d.]+) / max ([\d.]+) ms \(mean p50 ([\d.]+)\)", line)
        if m_lat:
            cells[cur]["trk_p99_ms"] = float(m_lat.group(1))
            cells[cur]["trk_max_ms"] = float(m_lat.group(2))
            cells[cur]["trk_p50_ms"] = float(m_lat.group(3))
        m_kv = re.match(r"^-\s+([a-z0-9_]+):\s+mean\s+([-\d.]+)", line.strip())
        if m_kv:
            k, v = m_kv.group(1), float(m_kv.group(2))
            key_map = {
                "cnt_bias": "bias",
                "cnt_mae": "mae",
                "cnt_recall": "recall",
                "cnt_id_ratio": "id_ratio",
                "cnt_ids_per_tracked_actor": "ids_per_actor",
                "cnt_actor_mean": "actor_mean",
                "det_ms_mean": "det_ms_mean",
                "det_fp_emerg_frames": "fp_emerg_frames",
                "det_frames": "det_frames",
                "trk_id_switches_all": "id_switches",
            }
            if k in key_map:
                cells[cur][key_map[k]] = v
    return {k: v for k, v in cells.items() if v}


def _read_status(p: Path) -> str:
    if not p.is_file():
        return "missing"
    return p.read_text(encoding="utf-8", errors="ignore").strip()


def sync_carla_reports(bridge_dir: str | Path, out_json: str | Path | None = None) -> dict[str, Any]:
    """Read CARLA E16/E17/E18 reports in strict read-only mode and merge with bundled profiles."""
    bdir = Path(bridge_dir)
    prof = load_empirical_profiles()
    out: dict[str, Any] = {
        "bridge_dir": str(bdir),
        "bridge_available": bdir.is_dir(),
        "e16_d_cells": dict(prof["carla_bytetrack"]["cells"]),
        "e17_status": "missing",
        "e17_tuned_cfg": {},
        "e18_status": "missing",
        "e18_reports": {},
    }

    if bdir.is_dir():
        parsed_d = _parse_e16_d(bdir / "REPORT_E16_D.md")
        for k, vals in parsed_d.items():
            out["e16_d_cells"].setdefault(k, {}).update(vals)

        out["e17_status"] = _read_status(bdir / "pipeline_e17" / "status.txt")
        tuned_p = bdir / "protocol_e17_tuned.json"
        if tuned_p.is_file():
            try:
                out["e17_tuned_cfg"] = json.loads(tuned_p.read_text(encoding="utf-8"))
            except Exception:
                pass

        e18_st = bdir / "pipeline_e18" / "stage_status.json"
        if e18_st.is_file():
            try:
                out["e18_status"] = json.loads(e18_st.read_text(encoding="utf-8"))
            except Exception:
                out["e18_status"] = _read_status(e18_st)

        for tag in ("T3b", "T1b", "Fb", "Cam4"):
            rp = bdir / f"REPORT_E18_{tag}.md"
            if rp.is_file():
                out["e18_reports"][tag] = rp.read_text(encoding="utf-8", errors="ignore")[:2500]

    if out_json is not None:
        op = Path(out_json)
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out
