"""Unified CLI entrypoints: smoke, run, sync-carla, report, figures."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from rcc.carla_bridge import sync_carla_reports
from rcc.experiments import load_config, run_smoke, run_suite
from rcc.plots import generate_all_figures
from rcc.report import generate_report


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="rcc", description="Resilient corridor control benchmark suite.")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_smk = sub.add_parser("smoke", help="Fast verification (<=15s, safe alongside CARLA).")
    p_smk.add_argument("--out", default="results/smoke")
    p_smk.add_argument("--config", default=None)

    p_run = sub.add_parser("run", help="Run Stage 1 + Stage 2 benchmark suite.")
    p_run.add_argument("--mode", choices=["quick", "full"], default="quick")
    p_run.add_argument("--out", default="results/quick")
    p_run.add_argument("--config", default=None)
    p_run.add_argument("--cities", nargs="*", default=None)
    p_run.add_argument("--run-all", action="store_true", help="Alias for --mode full + report + figures.")

    p_car = sub.add_parser("sync-carla", help="Read-only sync of E16/E17/E18 CARLA reports.")
    p_car.add_argument("--bridge-dir", default=None)
    p_car.add_argument("--out", default="results/carla_sync.json")

    p_rep = sub.add_parser("report", help="Generate REPORT.md from all_runs.csv.")
    p_rep.add_argument("--in", dest="in_dir", default="results/full")
    p_rep.add_argument("--out", default=None)

    p_fig = sub.add_parser("figures", help="Generate publication figures from all_runs.csv.")
    p_fig.add_argument("--in", dest="in_dir", default="results/full")
    p_fig.add_argument("--out", default=None)

    args = p.parse_args(argv)
    if args.cmd == "smoke":
        res = run_smoke(args.out, cfg_path=args.config)
        print(json.dumps(res, indent=2))
        return 0
    if args.cmd == "run":
        mode = "full" if args.run_all else args.mode
        csv_p = run_suite(mode=mode, out_dir=args.out, cfg_path=args.config, cities=args.cities)
        generate_report(Path(args.out))
        generate_all_figures(Path(args.out))
        print(f"COMPLETED -> {csv_p}")
        return 0
    if args.cmd == "sync-carla":
        cfg = load_config()
        bdir = args.bridge_dir or cfg["carla_bridge_dir"]
        res = sync_carla_reports(bdir, out_json=args.out)
        print(json.dumps({"bridge_available": res["bridge_available"], "e17_status": res["e17_status"], "e18_keys": list(res["e18_reports"].keys())}, indent=2))
        return 0
    if args.cmd == "report":
        out = generate_report(args.in_dir, args.out)
        print(f"REPORT -> {out}")
        return 0
    if args.cmd == "figures":
        figs = generate_all_figures(args.in_dir, args.out)
        print(f"FIGURES ({len(figs)}) -> {args.out or Path(args.in_dir) / 'figures'}")
        return 0
    return 1


def main_smoke() -> int:
    return main(["smoke"])


def main_run() -> int:
    return main(["run", *sys.argv[1:]])


def main_sync_carla() -> int:
    return main(["sync-carla", *sys.argv[1:]])


def main_report() -> int:
    return main(["report", *sys.argv[1:]])


def main_figures() -> int:
    return main(["figures", *sys.argv[1:]])


if __name__ == "__main__":
    raise SystemExit(main())
