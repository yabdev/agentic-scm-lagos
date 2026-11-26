"""Paired significance of every robustness and sensitivity comparison (A1 against B0, same seeds).

Added after the review of 10 November 2026, which asked whether the loss of the distance saving under real outage
durations was significant. For each variant and scenario in results/experiments/robustness.jsonl, it reports the paired
mean difference A1 - B0, its 95% t-interval and the Wilcoxon signed-rank p-value for the measures behind H1-H4, and
flags any significant difference whose sign is opposite to the main design's (a reversal, which would falsify H6).

Usage: python experiments/robustness_significance.py   (writes results/tests/robustness_significance.json)
"""
from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

from scipy import stats

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "results" / "experiments" / "robustness.jsonl"
OUT = REPO / "results" / "tests" / "robustness_significance.json"
# sign of A1 - B0 in the main design: H1 higher on-time rate, H2 fewer vehicle-km, H3 lower price, H4 (not supported)
MAIN_SIGN = {"on_time_rate": +1, "vehicle_km": -1, "consumer_paid_mean_ngn": -1, "fill_rate": -1}


def paired(a: dict, b: dict, key: str) -> dict:
    seeds = sorted(set(a) & set(b))
    d = [a[s][key] - b[s][key] for s in seeds]
    m = mean(d)
    h = float(stats.t.ppf(0.975, len(d) - 1)) * stdev(d) / math.sqrt(len(d))
    p = float(stats.wilcoxon(d).pvalue) if any(d) else 1.0
    base = mean(b[s][key] for s in seeds)
    return {"n": len(d), "diff": m, "lo": m - h, "hi": m + h, "wilcoxon_p": p, "rel_pct": 100 * m / base,
            "significant": bool((m - h > 0) or (m + h < 0))}


def main() -> None:
    cells: dict[tuple, dict] = defaultdict(dict)
    for line in open(SRC):
        r = json.loads(line)
        cells[(r.get("variant"), r["policy"], r["scenario"])][r["seed"]] = r
    out, reversals = [], []
    for (v, p, s) in sorted(k for k in cells if k[1] == "A1"):
        b = cells.get((v, "B0", s))
        if not b:
            continue
        for key, sign in MAIN_SIGN.items():
            res = {"variant": v, "scenario": s, "measure": key, **paired(cells[(v, p, s)], b, key)}
            res["reversal"] = bool(res["significant"] and math.copysign(1, res["diff"]) != sign)
            out.append(res)
            if res["reversal"]:
                reversals.append(res)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    json.dump({"comparisons": out, "reversals": reversals}, open(OUT, "w"), indent=1)
    for r in out:
        if r["variant"] == "es_outage" or not r["significant"]:
            print(f"{r['variant']:13s} {r['scenario']:12s} {r['measure']:24s} diff {r['diff']:+.4f} "
                  f"[{r['lo']:+.4f}, {r['hi']:+.4f}] p={r['wilcoxon_p']:.3g} {'*' if r['significant'] else 'n.s.'}")
    print(f"{len(out)} comparisons; {len(reversals)} significant reversals")


if __name__ == "__main__":
    main()
