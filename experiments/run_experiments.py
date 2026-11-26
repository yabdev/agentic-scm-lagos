"""Stage 6 — Replicated simulation experiments on the v2 marketplace design, and congestion sensitivity.

Design (v2, frozen on 22 October 2026 before the runs; the v1 design and its results are archived in
results/archive_v1/ and configs/archive/):
  policies  : B0 (conventional platform), A1 (agentic marketplace), A1-noPrice (A1 without price optimisation),
              A1-noForecast, A1-noCoord, A1-noSF
  scenarios : normal, power, connectivity, traffic, surge
  seeds     : 101..130 (30 replications; common random numbers across policies). Seeds 1-3 were used for
              development and are excluded from all reported results.
  sensitivity: congestion multipliers scaled by 0.7 and 1.3 for B0 and A1 in the normal and traffic scenarios,
              seeds 101..110.

Usage: python experiments/run_experiments.py --workers 2 [--sensitivity | --repro | --exploratory]

The router stops at the local optimum of its greedy-descent search (the wall-clock limit is only a safety cap that
each run checks was never reached), so that results do not depend on machine load. --repro re-runs seeds 101-105 of
the main design into repro_check.jsonl, so that exact reproduction can be verified.
Results are appended to results/experiments/runs.jsonl (resumable).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

POLICIES = ["B0", "A1", "A1-noPrice", "A1-noForecast", "A1-noCoord", "A1-noSF"]
SCENARIOS = ["normal", "power", "connectivity", "traffic", "surge"]
SEEDS = list(range(101, 131))
OUT = REPO / "results" / "experiments"


def one(job: tuple) -> dict:
    from agentic_scm.agents.agents import make_controller
    from agentic_scm.config import load_config
    from agentic_scm.physical.twin import Twin
    policy, scenario, seed, cong = job
    overrides = None
    if cong != 1.0:
        base = load_config().raw["network"]["congestion_by_hour"]
        overrides = {"network": {"congestion_by_hour": [1 + (c - 1) * cong for c in base]}}
    t0 = time.perf_counter()
    ctrl, sf = make_controller(policy, seed)
    m = Twin(load_config(overrides=overrides), ctrl, scenario=scenario, seed=seed, store_and_forward=sf).run()
    m["congestion_scale"] = cong
    m["runtime_s"] = time.perf_counter() - t0
    return m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--sensitivity", action="store_true")
    ap.add_argument("--exploratory", action="store_true",
                    help="post-hoc variant A1-longRoutes (replenishment route cap 480 min), seeds 101-110")
    ap.add_argument("--repro", action="store_true", help="repeat seeds 101-105 of the main design (reproduction check)")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / ("sensitivity.jsonl" if a.sensitivity else "exploratory.jsonl" if a.exploratory
                  else "repro_check.jsonl" if a.repro else "runs.jsonl")
    done = set()
    if path.exists():
        for line in path.read_text().splitlines():
            r = json.loads(line)
            done.add((r["policy"], r["scenario"], r["seed"], r.get("congestion_scale", 1.0)))
    if a.repro:
        jobs = [(p, s, seed, 1.0) for s in SCENARIOS for seed in SEEDS[:5] for p in POLICIES]
    elif a.exploratory:
        jobs = [("A1-longRoutes", s, seed, 1.0) for s in SCENARIOS for seed in SEEDS[:10]]
    elif a.sensitivity:
        jobs = [(p, s, seed, c) for c in (0.7, 1.3) for s in ("normal", "traffic") for p in ("B0", "A1")
                for seed in SEEDS[:10]]
    else:
        jobs = [(p, s, seed, 1.0) for s in SCENARIOS for seed in SEEDS for p in POLICIES]
    jobs = [j for j in jobs if j not in done]
    jobs.sort(key=lambda j: j[0] == "B0")  # B0 runs are much faster; run them last so the workers finish together
    print(f"{len(jobs)} runs to do -> {path}", flush=True)
    t0 = time.time()
    with Pool(a.workers) as pool, path.open("a") as f:
        for i, m in enumerate(pool.imap_unordered(one, jobs, chunksize=1), 1):
            f.write(json.dumps(m) + "\n")
            f.flush()
            if i % 25 == 0:
                print(f"{i}/{len(jobs)} done, {time.time() - t0:.0f}s", flush=True)
    print("finished", flush=True)


if __name__ == "__main__":
    main()
