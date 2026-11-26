"""Post-hoc robustness checks: real-data tests and one-at-a-time sensitivity of the assumed parameters.

Added on 11 October 2026, after the main results had been recorded. These runs are not
part of the frozen protocol and are reported as robustness checks. Every check compares B0 and A1 under common
random numbers; only the named parameter differs from the main configuration.

Real-data checks (seeds 101-130):
  es_outage     power scenario with outage durations set to the World Bank Enterprise Survey figure for Nigeria
                (average 11.6 hours; Nwanakwere & Uzoeto, 2019) instead of the assumed median of 2.5 hours.
  trace_demand  all five scenarios with walk-in demand taken from real daily sales records (UCI Online Retail II)
                instead of the gamma-Poisson demand model.

v2 (22 October 2026): A1 now uses the bounded error-scaling rule adopted after the v1 real-demand check. The
unbounded v1 rule (A1-unbounded) is re-run on the real demand records to confirm that the bound is still needed.

One-at-a-time sensitivity (seeds 101-110), each at a low and a high value:
  demand level (x0.7, x1.3), remote orders per day (x0.5, x2), fleet size (small, large),
  importer lead times (x0.5, x1.5), demand dispersion (shape 2 and 8), connectivity outage rate (x2),
  and the marketplace assumptions: equal markups for all companies, delivery tariff per km x2, dynamic-pricing
  sensitivity x2. (Congestion multipliers are varied by +/-30% in run_experiments.py --sensitivity.)

Usage: python experiments/robustness_checks.py --workers 2 [--only es_outage,trace_demand]
Results are appended to results/experiments/robustness.jsonl (resumable).
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

SCENARIOS = ["normal", "power", "connectivity", "traffic", "surge"]
SEEDS = list(range(101, 131))
OUT = REPO / "results" / "experiments" / "robustness.jsonl"

# Enterprise Survey average outage duration (hours). The twin draws lognormal durations with sigma 0.6, so the
# median is set to give this mean: median = mean / exp(sigma^2 / 2).
ES_OUTAGE_MEAN_H = 11.6


def _base_raw() -> dict:
    from agentic_scm.config import load_config
    return copy.deepcopy(load_config().raw)


def overrides_for(variant: str) -> dict | None:
    """Configuration overrides for each named variant (None = main configuration)."""
    if variant == "main":
        return None
    raw = _base_raw()
    if variant == "es_outage":
        sigma = raw["scenarios"]["power"]["duration_hours"]["sigma"]
        import math
        return {"scenarios": {"power": {"duration_hours": {"median": ES_OUTAGE_MEAN_H / math.exp(sigma ** 2 / 2),
                                                           "sigma": sigma}}}}
    if variant == "trace_demand":
        return {"demand": {"trace": {"file": "data/processed/online_retail_daily.csv", "min_coverage": 0.7}}}
    if variant.startswith("demand_x"):
        f = float(variant.split("x")[1])
        prods = [dict(p, base_daily=p["base_daily"] * f) for p in raw["products"]]
        return {"products": prods}
    if variant.startswith("orders_x"):
        f = float(variant.split("x")[1])
        return {"demand": {"consumer_orders_per_day": raw["demand"]["consumer_orders_per_day"] * f}}
    if variant in ("fleet_small", "fleet_large"):
        per = copy.deepcopy(raw["fleet"]["per_hub"])
        for h, d in per.items():
            if variant == "fleet_small":
                d["motorcycle"] = max(d.get("motorcycle", 0) - 1, 1)
            else:
                d["motorcycle"] = d.get("motorcycle", 0) + 1
                d["tricycle"] = d.get("tricycle", 0) + 1
        return {"fleet": {"per_hub": per}}
    if variant.startswith("lead_x"):
        f = float(variant.split("x")[1])
        ups = copy.deepcopy(raw["market"]["upstream"])
        for d in ups.values():
            d["lead_time_days"] = {"mean": d["lead_time_days"]["mean"] * f, "sd": d["lead_time_days"]["sd"] * f,
                                   "min": min(d["lead_time_days"]["min"], d["lead_time_days"]["mean"] * f)}
        return {"market": {"upstream": ups}}
    if variant == "markup_equal":
        sup = copy.deepcopy(raw["market"]["suppliers"])
        for d in sup.values():
            d["markup"] = {k: 0.115 for k in d["markup"]}
        return {"market": {"suppliers": sup}}
    if variant == "tariff_x2":
        tar = copy.deepcopy(raw["market"]["delivery_tariff"])
        for d in tar.values():
            d["per_km"] *= 2
        return {"market": {"delivery_tariff": tar}}
    if variant == "pricing_x2":
        return {"market": {"dynamic_pricing": {"sensitivity": raw["market"]["dynamic_pricing"]["sensitivity"] * 2}}}
    if variant.startswith("dispersion_"):
        return {"demand": {"dispersion": float(variant.split("_")[1])}}
    if variant == "conn_x2":
        return {"scenarios": {"connectivity": {"node_outages_per_day":
                                               raw["scenarios"]["connectivity"]["node_outages_per_day"] * 2}}}
    raise ValueError(variant)


def plan() -> list[tuple[str, str, str, int]]:
    jobs = []
    for p in ("B0", "A1"):
        jobs += [("es_outage", p, "power", s) for s in SEEDS]
        jobs += [("trace_demand", p, sc, s) for sc in SCENARIOS for s in SEEDS]
        ten = SEEDS[:10]
        for v, scs in [("demand_x0.7", ("normal", "surge")), ("demand_x1.3", ("normal", "surge")),
                       ("orders_x0.5", ("normal", "power")), ("orders_x2", ("normal", "power")),
                       ("fleet_small", ("normal", "traffic")), ("fleet_large", ("normal", "traffic")),
                       ("lead_x0.5", ("normal", "surge")), ("lead_x1.5", ("normal", "surge")),
                       ("dispersion_2", ("normal",)), ("dispersion_8", ("normal",)),
                       ("conn_x2", ("connectivity",)), ("markup_equal", ("normal",)), ("tariff_x2", ("normal",)),
                       ("pricing_x2", ("normal",))]:
            jobs += [(v, p, sc, s) for sc in scs for s in ten]
    # The unbounded v1 safety-stock rule on the real demand records (30 seeds), to confirm the bound is still needed.
    jobs += [("trace_demand", "A1-unbounded", sc, s) for sc in SCENARIOS for s in SEEDS]
    return jobs


def one(job: tuple[str, str, str, int]) -> dict:
    from agentic_scm.agents.agents import make_controller
    from agentic_scm.config import load_config
    from agentic_scm.physical.twin import Twin
    variant, policy, scenario, seed = job
    t0 = time.perf_counter()
    ctrl, sf = make_controller(policy, seed)
    m = Twin(load_config(overrides=overrides_for(variant)), ctrl, scenario=scenario, seed=seed,
             store_and_forward=sf).run()
    m["variant"] = variant
    m["runtime_s"] = time.perf_counter() - t0
    return m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--only", default="", help="comma-separated variants to run")
    a = ap.parse_args()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if OUT.exists():
        for line in OUT.read_text().splitlines():
            r = json.loads(line)
            done.add((r["variant"], r["policy"], r["scenario"], r["seed"]))
    jobs = [j for j in plan() if j not in done]
    if a.only:
        keep = set(a.only.split(","))
        jobs = [j for j in jobs if j[0] in keep]
    # A1 runs are about 20 times slower than B0 runs; start them first so the workers finish together.
    jobs.sort(key=lambda j: j[1] == "B0")
    print(f"{len(jobs)} runs to do -> {OUT}", flush=True)
    t0 = time.time()
    with Pool(a.workers) as pool, OUT.open("a") as f:
        for i, m in enumerate(pool.imap_unordered(one, jobs, chunksize=1), 1):
            f.write(json.dumps(m) + "\n")
            f.flush()
            if i % 25 == 0:
                print(f"{i}/{len(jobs)} done, {time.time() - t0:.0f}s", flush=True)
    print("finished", flush=True)


if __name__ == "__main__":
    main()
