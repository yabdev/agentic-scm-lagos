"""Layer 4 model evaluation — vehicle routing on Lagos instances.

Random consumer-delivery instances are drawn on the Lagos network (OSRM free-flow times with the 10:00
congestion multiplier). For each hub and instance size, the OR-Tools solver used by the Fleet Agent is compared
with a nearest-neighbour multi-stop heuristic and with one-stop trips (the baseline dispatcher), on the same
vehicles (3 motorcycles + 2 tricycles). Reported: vehicle minutes, vehicle-km, stops served, and solve time.

Usage: python experiments/routing_eval.py --instances 100
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from agentic_scm.config import load_config  # noqa: E402
from agentic_scm.models.routing import SOLVE_STATS, Stop, VehicleSpec, direct_trips, greedy_routes, route_minutes, solve_vrp  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--instances", type=int, default=100)
    ap.add_argument("--out", default=str(REPO / "results" / "routing"))
    a = ap.parse_args()
    cfg = load_config()
    raw = cfg.raw
    cong = raw["network"]["congestion_by_hour"][10]
    sens = raw["fleet"]["congestion_sensitivity"]
    svc = raw["network"]["service_time_min"]
    cap = raw["fleet"]["capacity_units"]
    vols = [p["volume"] for p in raw["products"]]
    tfn = lambda x, y, vt: cfg.free_flow(x, y) * (1 + (cong - 1) * sens[vt])  # noqa: E731
    rng = np.random.default_rng(2026)
    res = {}
    for n in (6, 10, 14):
        rows = {k: {"minutes": [], "km": [], "served": [], "ms": []} for k in ("ortools", "greedy", "direct")}
        for _ in range(a.instances):
            hub = cfg.hubs[rng.integers(len(cfg.hubs))]
            zones = rng.choice(cfg.retailers, n)
            stops = [Stop(str(z), float(rng.integers(1, 4) * vols[rng.integers(len(vols))])) for z in zones]
            vehicles = [VehicleSpec(f"m{i}", cap["motorcycle"], "motorcycle") for i in range(3)] + \
                       [VehicleSpec(f"t{i}", cap["tricycle"], "tricycle") for i in range(2)]
            for name in rows:
                t0 = time.perf_counter()
                if name == "ortools":
                    routes = solve_vrp(hub, stops, vehicles, tfn, svc, max_route_min=240)
                elif name == "greedy":
                    routes = greedy_routes(hub, stops, vehicles, tfn, svc, max_route_min=240)
                else:
                    routes = direct_trips(stops, vehicles)
                ms = (time.perf_counter() - t0) * 1000
                mins = sum(route_minutes(hub, [stops[i].node for i in seq], vehicles[vi].vtype, tfn, svc[vehicles[vi].vtype])
                           for vi, seq in routes)
                km = 0.0
                for vi, seq in routes:
                    path = [hub] + [stops[i].node for i in seq] + [hub]
                    km += sum(cfg.km(p, q) for p, q in zip(path, path[1:]))
                served = sum(len(seq) for _, seq in routes)
                rows[name]["minutes"].append(mins / max(served, 1))
                rows[name]["km"].append(km / max(served, 1))
                rows[name]["served"].append(served / n)
                rows[name]["ms"].append(ms)
        res[f"n{n}"] = {k: {"minutes_per_stop": statistics.fmean(v["minutes"]), "km_per_stop": statistics.fmean(v["km"]),
                            "share_served": statistics.fmean(v["served"]),
                            "solve_p50_ms": statistics.median(v["ms"]),
                            "solve_p95_ms": sorted(v["ms"])[int(0.95 * (len(v["ms"]) - 1))]} for k, v in rows.items()}
    res["_meta"] = {"router_calls": SOLVE_STATS["calls"], "router_cap_reached": SOLVE_STATS["cap_reached"]}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "routing_eval.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    for n, d in res.items():
        if n.startswith("_"):
            print(n, d)
            continue
        for k, v in d.items():
            print(n, f"{k:8}", {m: round(x, 3) for m, x in v.items()})


if __name__ == "__main__":
    main()
