"""RQ4 — Small local language model versus rule-based parsing for natural-language order intake.

Evaluates on the held-out constructed test set (data/nl_orders/test.jsonl):
  * rules            — RuleParser (written from the development set only)
  * slm-0.5b, slm-1.5b — Qwen2.5 instruct models (Q4_K_M GGUF) via llama.cpp on CPU, schema-constrained JSON
  * hybrid-<model>   — rules first; the SLM only when the rule output is incomplete (computed from the logged
                       per-item outputs, with latency = rules + SLM when consulted)

Each SLM runs in its own subprocess so that peak resident memory can be measured per model.

Usage:  python experiments/slm_eval.py --models-dir models --out results/slm
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import resource
import statistics
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from agentic_scm.models.language import LocalSLM, RuleParser, complete, timed_parse  # noqa: E402

FIELDS = ("intent", "sku", "qty", "zone", "order_id")
MODELS = {"slm-0.5b": "qwen2.5-0.5b-instruct-q4_k_m.gguf", "slm-1.5b": "qwen2.5-1.5b-instruct-q4_k_m.gguf"}


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def score(rows: list[dict], preds: list[dict]) -> dict:
    n = len(rows)
    intent_ok = sum(p["intent"] == r["intent"] for r, p in zip(rows, preds))
    exact = sum(all(p[k] == r[k] for k in FIELDS) for r, p in zip(rows, preds))
    tp = fp = fn = 0
    for r, p in zip(rows, preds):
        for k in FIELDS[1:]:
            g, q = r[k], p[k]
            if q is not None and q == g:
                tp += 1
            else:
                if q is not None:
                    fp += 1
                if g is not None:
                    fn += 1
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    by_lang = {}
    for lang in sorted({r["lang"] for r in rows}):
        idx = [i for i, r in enumerate(rows) if r["lang"] == lang]
        by_lang[lang] = {"n": len(idx),
                         "intent_acc": sum(preds[i]["intent"] == rows[i]["intent"] for i in idx) / len(idx),
                         "exact": sum(all(preds[i][k] == rows[i][k] for k in FIELDS) for i in idx) / len(idx)}
    return {"n": n, "intent_acc": intent_ok / n, "exact_match": exact / n, "slot_precision": prec,
            "slot_recall": rec, "slot_f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0, "by_lang": by_lang}


def latency_summary(ms: list[float]) -> dict:
    s = sorted(ms)
    return {"p50_ms": statistics.median(s), "p95_ms": s[int(round(0.95 * (len(s) - 1)))], "mean_ms": statistics.fmean(s)}


def run_one(model_file: str, test: Path, out: Path, threads: int = 2) -> None:
    rows = load(test)
    t0 = time.perf_counter()
    slm = LocalSLM(model_file, n_threads=threads).load()
    load_s = time.perf_counter() - t0
    preds, ms, errors = [], [], 0
    for r in rows:
        try:
            p, t = timed_parse(slm, r["text"])
        except Exception:
            p, t = {k: None for k in FIELDS}, 0.0
            errors += 1
        preds.append(p)
        ms.append(t)
    peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    out.write_text(json.dumps({"preds": preds, "ms": ms, "load_s": load_s, "errors": errors, "peak_rss_mb": peak_mb,
                               "model_file": Path(model_file).name,
                               "model_bytes": os.path.getsize(model_file)}), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models-dir", default=str(REPO / "models"))
    ap.add_argument("--test", default=str(REPO / "data" / "nl_orders" / "test.jsonl"))
    ap.add_argument("--out", default=str(REPO / "results" / "slm"))
    ap.add_argument("--one", nargs=2, help=argparse.SUPPRESS)
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    if a.one:
        run_one(a.one[0], Path(a.test), Path(a.one[1]), a.threads)
        return
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = load(Path(a.test))
    rp = RuleParser()
    rule_preds, rule_ms = zip(*[timed_parse(rp, r["text"]) for r in rows])
    results = {"rules": {**score(rows, list(rule_preds)), **latency_summary(list(rule_ms)), "peak_rss_mb": None,
                         "model_mb": 0}}
    raw = {"rules": {"preds": list(rule_preds), "ms": list(rule_ms)}}
    for name, fname in MODELS.items():
        mf = Path(a.models_dir) / fname
        if not mf.exists():
            print(f"skip {name}: {mf} missing")
            continue
        tmp = out / f"{name}_raw.json"
        subprocess.run([sys.executable, __file__, "--test", a.test, "--threads", str(a.threads), "--one", str(mf), str(tmp)], check=True)
        d = json.loads(tmp.read_text(encoding="utf-8"))
        raw[name] = d
        results[name] = {**score(rows, d["preds"]), **latency_summary(d["ms"]), "peak_rss_mb": d["peak_rss_mb"],
                         "model_mb": d["model_bytes"] / 2 ** 20, "load_s": d["load_s"], "errors": d["errors"]}
        hyb, hyb_ms, used = [], [], 0
        for i, r in enumerate(rows):
            rr = rule_preds[i]
            if complete(rr):
                hyb.append(rr)
                hyb_ms.append(rule_ms[i])
            else:
                s = dict(d["preds"][i])
                for k in FIELDS[1:]:
                    if s[k] is None and rr[k] is not None and s["intent"] == rr["intent"]:
                        s[k] = rr[k]
                hyb.append(s)
                hyb_ms.append(rule_ms[i] + d["ms"][i])
                used += 1
        results[f"hybrid-{name[4:]}"] = {**score(rows, hyb), **latency_summary(hyb_ms), "slm_share": used / len(rows),
                                         "peak_rss_mb": d["peak_rss_mb"], "model_mb": d["model_bytes"] / 2 ** 20}
    results["_meta"] = {"date": time.strftime("%Y-%m-%d"), "cpu": platform.processor() or platform.machine(),
                        "threads": a.threads, "python": platform.python_version(), "n_test": len(rows)}
    (out / "slm_results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    errs = []
    for i, r in enumerate(rows):
        row = {"id": r["id"], "lang": r["lang"], "text": r["text"], "gold": {k: r[k] for k in FIELDS}}
        for name in raw:
            row[name] = raw[name]["preds"][i]
        errs.append(row)
    (out / "slm_predictions.json").write_text(json.dumps(errs, indent=1, ensure_ascii=False), encoding="utf-8")
    for k, v in results.items():
        if not k.startswith("_"):
            print(f"{k:12} intent={v['intent_acc']:.3f} exact={v['exact_match']:.3f} slotF1={v['slot_f1']:.3f} "
                  f"p50={v['p50_ms']:.1f}ms p95={v['p95_ms']:.1f}ms")


if __name__ == "__main__":
    main()
