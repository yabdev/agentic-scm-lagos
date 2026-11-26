"""Turn the v2 result files into the tables and named numbers used by the thesis (paper/v2/numbers.json).

Every number quoted in Chapters Three to Five comes from here, so the text cannot drift from the results.
Usage: python paper/v2/analysis_v2.py
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
RES = REPO / "results"
sys.path.insert(0, str(REPO / "src"))
SCEN = ["normal", "power", "connectivity", "traffic", "surge"]
POL = ["B0", "A1", "A1-noPrice", "A1-noForecast", "A1-noCoord", "A1-noSF"]
SEEDS = list(range(101, 131))
# key: (label, scale, decimals, higher is better)
MET = {
    "on_time_rate": ("On-time rate (%)", 100, 1, True),
    "fill_rate": ("Walk-in fill rate (%)", 100, 2, True),
    "lost_units": ("Lost walk-in units", 1, 0, False),
    "cycle_mean_h": ("Mean cycle time (h)", 1, 2, False),
    "cycle_p95_h": ("p95 cycle time (h)", 1, 2, False),
    "vehicle_km": ("Vehicle-km", 1, 0, False),
    "cost_per_day_ngn": ("Cost index (₦ thousand/day)", 1e-3, 0, False),
    "events_dropped": ("Events dropped", 1, 0, False),
    "reallocations": ("Reallocations", 1, 0, False),
    "goods_price_index": ("Goods price index", 1, 3, False),
    "consumer_paid_mean_ngn": ("Paid per order (₦)", 1, 0, False),
    "delivery_mean_ngn": ("Delivery per order (₦)", 1, 0, False),
    "supplier_gross_margin_ngn": ("Suppliers' gross margin (₦ million)", 1e-6, 1, True),
    "purchase_price_index": ("Purchase price index", 1, 3, False),
    "driver_margin_per_day_mean": ("Driver's margin per day (₦)", 1, 0, True),
    "driver_margin_per_day_min": ("Lowest driver's margin per day (₦)", 1, 0, True),
    "fees_ngn": ("Delivery fees (₦ million)", 1e-6, 1, None),
    "owner_margin_ngn": ("Fleet owners' margin (₦ million)", 1e-6, 1, True),
    "consumer_goods_ngn": ("Consumer goods spending (₦ million)", 1e-6, 1, None),
    "consumer_delivery_ngn": ("Consumers' delivery charges (₦ million)", 1e-6, 1, None),
    "b2b_fees_ngn": ("Shops' delivery charges (₦ million)", 1e-6, 1, None),
}


def fmt(x, d):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "–"
    out = f"{x:,.{d}f}"
    return out[1:] if out.startswith("-") and float(out[1:].replace(",", "")) == 0 else out


def mci(xs):
    xs = np.asarray(xs, float)
    if len(xs) < 2:
        return (float(xs.mean()) if len(xs) else float("nan")), 0.0
    return float(xs.mean()), float(stats.t.ppf(0.975, len(xs) - 1) * xs.std(ddof=1) / math.sqrt(len(xs)))


def load(name):
    p = RES / "experiments" / name
    rows = [json.loads(l) for l in p.read_text().splitlines()] if p.exists() else []
    for r in rows:  # delivery charges paid by shops for replenishment (one charge per stop)
        if "fees_ngn" in r and "consumer_delivery_ngn" in r:
            r["b2b_fees_ngn"] = r["fees_ngn"] - r["consumer_delivery_ngn"]
    return rows


def by(runs, pol, sc, k, cong=1.0, variant=None):
    out = {}
    for r in runs:
        if r["policy"] == pol and r["scenario"] == sc and r.get("congestion_scale", 1.0) == cong \
                and (variant is None or r.get("variant") == variant):
            out[r["seed"]] = r[k]
    return out


def paired(runs, a, b, sc, k, cong=1.0, variant=None, variant_b=None, runs_b=None):
    xa = by(runs, a, sc, k, cong, variant)
    xb = by(runs_b if runs_b is not None else runs, b, sc, k, cong, variant_b if variant_b is not None else variant)
    seeds = sorted(set(xa) & set(xb))
    if len(seeds) < 2:
        return None
    d = np.array([xa[s] - xb[s] for s in seeds], float)
    m, h = mci(d)
    try:
        p = float(stats.wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
    except ValueError:
        p = 1.0
    base = float(np.mean([xb[s] for s in seeds]))
    return {"n": len(seeds), "mean": m, "half": h, "p": p, "pct": 100 * m / base if base else float("nan"),
            "sig": abs(m) > h}


def cell(runs, pol, sc, k, **kw):
    _, s, d, _ = MET[k]
    vals = [v * s for v in by(runs, pol, sc, k, **kw).values()]
    if not vals:
        return "–", float("nan")
    m, h = mci(vals)
    return f"{fmt(m, d)} ± {fmt(h, d)}", m


def dcell(r, k):
    if r is None:
        return "–"
    _, s, d, _ = MET[k]
    return f"{fmt(r['mean'] * s, d)} [{fmt((r['mean'] - r['half']) * s, d)}, {fmt((r['mean'] + r['half']) * s, d)}]" + \
        ("*" if r["sig"] else "")


def main():
    N = {}
    runs = load("runs.jsonl")
    N["n_main_runs"] = len(runs)
    base = [r for r in runs if r["policy"] == "B0" and r["scenario"] == "normal"]
    if base:
        rec_days = 18
        N["walkin_per_day"] = fmt(float(np.mean([r["daily"][-1]["walkin_demand"] for r in base])) / rec_days, 0)
        N["orders_per_day"] = fmt(float(np.mean([r["orders"] for r in base])) / rec_days, 0)
    ts = RES / "tests" / "pytest_summary.json"
    if ts.exists():
        t = json.loads(ts.read_text(encoding="utf-8"))
        N["tests_total"] = t["passed"] + t["failed"]
        N["tests_passed"] = t["passed"]
    N["loc_src"] = f"{sum(len(p.read_text(encoding='utf-8').splitlines()) for p in (REPO / 'src').rglob('*.py')):,}"
    # ------------------------------------------------------------ main operations table (Table 4.5)
    keys = ["on_time_rate", "cycle_p95_h", "fill_rate", "lost_units", "vehicle_km", "cost_per_day_ngn"]
    rows = []
    for sc in SCEN:
        for p in ("B0", "A1"):
            row = [sc if p == "B0" else "", p]
            for k in keys:
                c, _ = cell(runs, p, sc, k)
                r = paired(runs, "A1", "B0", sc, k) if p == "A1" else None
                row.append(c + ("*" if r and r["sig"] else ""))
            rows.append(row)
    N["T_main"] = rows
    # ------------------------------------------------------------ marketplace table (Table 4.6)
    mk = ["goods_price_index", "consumer_paid_mean_ngn", "delivery_mean_ngn", "supplier_gross_margin_ngn",
          "purchase_price_index", "driver_margin_per_day_mean"]
    rows = []
    for sc in SCEN:
        for p in ("B0", "A1-noPrice", "A1"):
            row = [sc if p == "B0" else "", p]
            for k in mk:
                c, _ = cell(runs, p, sc, k)
                row.append(c)
            rows.append(row)
    N["T_market"] = rows
    # ------------------------------------------------------------ paired differences (Appendix)
    dk = ["on_time_rate", "fill_rate", "lost_units", "vehicle_km", "cost_per_day_ngn", "consumer_paid_mean_ngn",
          "driver_margin_per_day_mean"]
    N["T_diff"] = [[sc] + [dcell(paired(runs, "A1", "B0", sc, k), k) for k in dk] for sc in SCEN]
    abl = [a for a in POL if a not in ("B0", "A1")]
    N["T_abl"] = [[sc if i == 0 else "", a] + [dcell(paired(runs, a, "A1", sc, k), k) for k in dk]
                  for sc in SCEN for i, a in enumerate(abl)]
    # ------------------------------------------------------------ named numbers per scenario/policy
    for sc in SCEN:
        for p in POL:
            for k in MET:
                v = list(by(runs, p, sc, k).values())
                if v:
                    _, s, d, _ = MET[k]
                    N[f"M_{p}_{sc}_{k}"] = fmt(float(np.mean(v)) * s, d)
                    N[f"MV_{p}_{sc}_{k}"] = float(np.mean(v))
        for a in POL[1:]:
            for k in MET:
                r = paired(runs, a, "B0", sc, k)
                if r:
                    N[f"P_{a}_{sc}_{k}"] = f"{r['pct']:.1f}"
                    N[f"S_{a}_{sc}_{k}"] = r["sig"]
                r = paired(runs, a, "A1", sc, k) if a != "A1" else None
                if r:
                    N[f"PA_{a}_{sc}_{k}"] = f"{r['pct']:.1f}"
                    N[f"SA_{a}_{sc}_{k}"] = r["sig"]
                    _, s, d, _ = MET[k]
                    N[f"DA_{a}_{sc}_{k}"] = fmt(r["mean"] * s, d)
    for k in MET:
        r = [paired(runs, "A1", "B0", sc, k) for sc in SCEN]
        r = [x for x in r if x]
        if r:
            N[f"RANGE_A1_B0_{k}"] = (f"{min(x['pct'] for x in r):.1f}", f"{max(x['pct'] for x in r):.1f}")
    # ------------------------------------------------------------ windowed disruptions
    win = []
    for sc, (w0, w1) in (("traffic", (8, 14)), ("surge", (10, 12))):
        for p in ("B0", "A1"):
            pre, wn, lost, rec = [], [], [], []
            for r in [r for r in runs if r["policy"] == p and r["scenario"] == sc]:
                d = r["daily"]
                ot = [x["orders_on_time"] / x["orders_due"] if x["orders_due"] else np.nan for x in d]
                lu = np.diff([0] + [x["lost_units"] for x in d])
                pm = np.nanmean(ot[3:8])
                pre.append(pm)
                wn.append(np.nanmean(ot[w0:w1 + 1]))
                lost.append(lu[w0:w1 + 1].mean())
                after = [i - w1 for i in range(w1 + 1, len(ot)) if ot[i] >= pm - 0.02]
                rec.append(after[0] if after else np.nan)
            if not pre:
                continue
            a, b = 100 * np.mean(pre), 100 * np.mean(wn)
            win.append([f"{sc} (days {w0}–{w1})" if p == "B0" else "", p, f"{a:.1f}", f"{b:.1f}", f"{a - b:.1f}",
                        f"{np.mean(lost):.1f}", f"{np.nanmean(rec):.1f}"])
            N[f"W_{sc}_{p}"] = {"pre": f"{a:.1f}", "win": f"{b:.1f}", "drop": f"{a - b:.1f}", "lost": f"{np.mean(lost):.1f}",
                                "rec": f"{np.nanmean(rec):.1f}"}
    N["T_window"] = win
    # ------------------------------------------------------------ daily series for figures
    # (computed in figures_v2.py)
    # ------------------------------------------------------------ robustness
    rob = load("robustness.jsonl")
    N["n_robust_runs"] = len(rob)
    rk = ["on_time_rate", "fill_rate", "lost_units", "vehicle_km", "cost_per_day_ngn", "consumer_paid_mean_ngn"]
    real = []
    for variant, scs in (("es_outage", ["power"]), ("trace_demand", SCEN)):
        for sc in scs:
            for p in ("B0", "A1", "A1-unbounded"):
                vals = by(rob, p, sc, "on_time_rate", variant=variant)
                if not vals:
                    continue
                row = [f"{'real outage durations' if variant == 'es_outage' else 'real demand'}, {sc}" if p == "B0" else "", p]
                for k in rk:
                    c, _ = cell([r for r in rob if r.get("variant") == variant], p, sc, k)
                    rr = paired([r for r in rob if r.get("variant") == variant], p, "B0", sc, k) if p != "B0" else None
                    row.append(c + ("*" if rr and rr["sig"] else ""))
                real.append(row)
                for k in MET:
                    v = list(by(rob, p, sc, k, variant=variant).values())
                    if v:
                        _, s, d, _ = MET[k]
                        N[f"R_{variant}_{p}_{sc}_{k}"] = fmt(float(np.mean(v)) * s, d)
                if variant == "trace_demand":
                    peaks = [max(x["held_units"] for x in r["daily"]) for r in rob
                             if r.get("variant") == variant and r["policy"] == p and r["scenario"] == sc and "daily" in r]
                    if peaks:
                        N[f"PEAK_{p}_{sc}"] = float(np.median(peaks))
                        N[f"RUNAWAY_{p}_{sc}"] = int(sum(x > 3 * np.median([max(y["held_units"] for y in r2["daily"])
                                                                             for r2 in rob if r2.get("variant") == variant and r2["policy"] == "B0" and r2["scenario"] == sc])
                                                         for x in peaks))
    N["T_real"] = real
    # one-at-a-time sensitivity (direction of each A1-B0 difference vs the main design on the same seeds)
    sens_rows, reversed_n, same_n, checks = [], 0, 0, 0
    variants = [("demand_x0.7", ["normal", "surge"]), ("demand_x1.3", ["normal", "surge"]), ("orders_x0.5", ["normal", "power"]),
                ("orders_x2", ["normal", "power"]), ("fleet_small", ["normal", "traffic"]), ("fleet_large", ["normal", "traffic"]),
                ("lead_x0.5", ["normal", "surge"]), ("lead_x1.5", ["normal", "surge"]), ("dispersion_2", ["normal"]),
                ("dispersion_8", ["normal"]), ("conn_x2", ["connectivity"]), ("markup_equal", ["normal"]),
                ("tariff_x2", ["normal"]), ("pricing_x2", ["normal"])]
    sk = ["on_time_rate", "fill_rate", "vehicle_km", "cost_per_day_ngn", "consumer_paid_mean_ngn", "driver_margin_per_day_mean"]
    main10 = [r for r in runs if r["seed"] <= 110]
    for v, scs in variants:
        sub = [r for r in rob if r.get("variant") == v]
        for sc in scs:
            ds = [paired(sub, "A1", "B0", sc, k) for k in sk]
            if any(x is None for x in ds):
                continue
            ref = [paired(main10, "A1", "B0", sc, k) for k in sk]
            checks += 1
            rev = sum(1 for x, y in zip(ds, ref) if y and x["sig"] and y["sig"] and np.sign(x["mean"]) != np.sign(y["mean"]))
            same = all((x["sig"] == y["sig"]) and (not x["sig"] or np.sign(x["mean"]) == np.sign(y["mean"]))
                       for x, y in zip(ds, ref) if y)
            reversed_n += rev > 0
            same_n += same
            det = N.setdefault("SENS_DETAIL", {}).setdefault(v, {"same": 0, "reversed": 0})
            det["same"] += int(same)
            det["reversed"] += int(rev > 0)
            sens_rows.append([v, sc] + [dcell(x, k) for x, k in zip(ds, sk)])
    N["T_sens"] = sens_rows
    N["SENS_CHECKS"], N["SENS_SAME"], N["SENS_REVERSED"] = checks, same_n, reversed_n
    # the three marketplace values: A1-B0 differences (percent of B0) against the main design on the same seeds
    mk_keys = ["consumer_paid_mean_ngn", "supplier_gross_margin_ngn", "vehicle_km", "driver_margin_per_day_mean"]
    N["SENS_MKT"] = {}
    for v in ("ref", "markup_equal", "tariff_x2", "pricing_x2"):
        sub = main10 if v == "ref" else [r for r in rob if r.get("variant") == v]
        res = {k: paired(sub, "A1", "B0", "normal", k) for k in mk_keys}
        if all(res.values()):
            N["SENS_MKT"][v] = {k: {"pct": x["pct"], "sig": bool(x["sig"])} for k, x in res.items()}
    # congestion sensitivity
    sens = load("sensitivity.jsonl") + [r for r in runs if r["seed"] <= 110 and r["policy"] in ("B0", "A1")
                                        and r["scenario"] in ("normal", "traffic")]
    cong = []
    for c in (0.7, 1.0, 1.3):
        for sc in ("normal", "traffic"):
            km = paired(sens, "A1", "B0", sc, "vehicle_km", c)
            ot_b = by(sens, "B0", sc, "on_time_rate", c)
            ot_a = by(sens, "A1", sc, "on_time_rate", c)
            fr = paired(sens, "A1", "B0", sc, "fill_rate", c)
            co = paired(sens, "A1", "B0", sc, "cost_per_day_ngn", c)
            if km is None:
                continue
            seeds = sorted(set(ot_a) & set(ot_b) & set(range(101, 111)))
            cong.append([str(c), sc, f"{100 * np.mean([ot_b[s] for s in seeds]):.1f}", f"{100 * np.mean([ot_a[s] for s in seeds]):.1f}",
                         f"{km['pct']:.1f}", f"{100 * fr['mean']:.2f}", f"{co['pct']:.1f}"])
    N["T_cong"] = cong
    # ------------------------------------------------------------ cost break-even (lost-sale cost)
    from agentic_scm.config import load_config
    cfg = load_config().raw
    lost_c = cfg["costs"]["lost_sale_ngn_per_unit"]
    be = []
    for sc in SCEN:
        a = {r["seed"]: r for r in runs if r["policy"] == "A1" and r["scenario"] == sc}
        b = {r["seed"]: r for r in runs if r["policy"] == "B0" and r["scenario"] == sc}
        seeds = sorted(set(a) & set(b))
        if not seeds:
            continue
        d_other = np.mean([(a[s]["total_cost_ngn"] - a[s]["lost_units"] * lost_c) - (b[s]["total_cost_ngn"] - b[s]["lost_units"] * lost_c) for s in seeds])
        d_lost = np.mean([a[s]["lost_units"] - b[s]["lost_units"] for s in seeds])
        brk = -d_other / d_lost if d_lost > 0 else float("inf")
        be.append([sc, fmt(d_other / 18, 0), fmt(d_lost, 1), "never" if not np.isfinite(brk) else fmt(brk, 0)])
        N[f"BREAK_{sc}"] = brk
    N["T_break"] = be
    finite = [N[f"BREAK_{s}"] for s in SCEN if f"BREAK_{s}" in N and np.isfinite(N[f"BREAK_{s}"])]
    N["BREAK_MIN"] = fmt(min(finite), 0) if finite else "never"
    # ------------------------------------------------------------ reproduction and router
    rep = load("repro_check.jsonl")
    mainidx = {(r["policy"], r["scenario"], r["seed"]): r for r in runs}
    keys_r = ("lost_units", "on_time_rate", "fill_rate", "trips", "vehicle_km", "cycle_mean_h", "cycle_p95_h",
              "reallocations", "events_dropped", "total_cost_ngn", "consumer_paid_mean_ngn", "driver_margin_ngn")
    pairs = [(mainidx[(r["policy"], r["scenario"], r["seed"])], r) for r in rep if (r["policy"], r["scenario"], r["seed"]) in mainidx]
    same = [all(abs(a[k] - b[k]) < 1e-6 for k in keys_r) for a, b in pairs]
    N["REPRO_PAIRS"], N["REPRO_SAME"] = len(pairs), int(sum(same))
    diffs = [(a, b) for (a, b), s in zip(pairs, same) if not s]
    N["REPRO_MAX_P95_S"] = fmt(max((abs(a["cycle_p95_h"] - b["cycle_p95_h"]) * 3600 for a, b in diffs), default=0), 0)
    N["REPRO_KEYS"] = sorted({k for a, b in diffs for k in keys_r if abs(a[k] - b[k]) > 1e-6})
    every = runs + load("sensitivity.jsonl") + rep + rob
    N["router_calls"] = f"{sum(r.get('router_calls', 0) for r in every):,}"
    N["router_capped"] = sum(r.get("router_cap_reached", 0) for r in every)
    N["all_runs"] = f"{len(every):,}"
    N["n_sens_runs"] = len(load("sensitivity.jsonl"))
    N["n_repro_runs"] = len(rep)
    # ------------------------------------------------------------ components
    for name, path in (("forecast", RES / "forecast" / "forecast_eval.json"), ("routing", RES / "routing" / "routing_eval.json"),
                       ("llm", RES / "llm" / "llm_results.json"), ("llm_noisy", RES / "llm_noisy" / "llm_results.json"),
                       ("assistant", RES / "assistant" / "assistant_results.json"), ("api", RES / "platform" / "api_bench.json")):
        if path.exists():
            d = json.loads(path.read_text(encoding="utf-8"))
            # A frontier-model run in which calls failed (no network, no credit) measured the fallback, not the model:
            # never report it as a model result.
            if name in ("llm", "llm_noisy") and d.get("frontier", {}).get("errors", 0) > 0:
                print(f"WARNING: {path} has {d['frontier']['errors']} failed model calls; not used")
                continue
            if name == "assistant":
                bad = sum(1 for r in d["rows"] if r["mode"] == "frontier" and "unavailable" in str(r.get("path")))
                if bad:
                    print(f"WARNING: {path} has {bad} answers where the model was unavailable; not used")
                    continue
                # manual review: overrides of the automatic score, kept in a separate file so both are visible
                mr = RES / "assistant" / "manual_review.json"
                ov = {(o["mode"], o["id"], o["lang"]): o for o in json.loads(mr.read_text(encoding="utf-8"))["overrides"]} \
                    if mr.exists() else {}
                for r in d["rows"]:
                    o = ov.get((r["mode"], r["id"], r["lang"]))
                    r["auto_correct"] = r["correct"]
                    if o:
                        r["correct"], r["review_note"] = o["correct"], o["reason"]
                for mode in ("frontier", "fallback"):
                    rs = [r for r in d["rows"] if r["mode"] == mode]
                    s = d["summary"].get(mode)
                    if not rs or not s:
                        continue
                    acc = lambda sel: round(sum(r["correct"] for r in sel) / len(sel), 3) if sel else None
                    s["accuracy_auto"] = s["accuracy"]
                    s["accuracy"] = acc(rs)
                    s["by_lang"] = {l: acc([r for r in rs if r["lang"] == l]) for l in ("english", "pidgin")}
                    s["by_role"] = {ro: acc([r for r in rs if r["role"] == ro]) for ro in sorted({r["role"] for r in rs})}
                    s["reviewed_changes"] = sum(1 for r in rs if r["correct"] != r["auto_correct"])
                N["C_assistant_rows"] = [r for r in d["rows"] if r["mode"] == "frontier"]
                d = d["summary"]
            N[f"C_{name}"] = d
    # ------------------------------------------------------------ price table and network facts (Chapter Three)
    old = json.loads((HERE / "numbers.json").read_text(encoding="utf-8")) if (HERE / "numbers.json").exists() else {}
    for k in ("osrm_median_km", "llm_name", "llm_id", "price_table"):
        if k in old:
            N.setdefault(k, old[k])
    (HERE / "numbers.json").write_text(json.dumps(N, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    print("main runs", len(runs), "robustness", len(rob), "repro pairs", len(pairs), "same", sum(same))


if __name__ == "__main__":
    main()
