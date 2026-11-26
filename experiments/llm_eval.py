"""Language understanding with a frontier model versus rules (v2 design, 22 October 2026).

Evaluates order intake on the held-out constructed test sets (data/nl_orders/test.jsonl, 137 messages, and the
typo-perturbed copy test_noisy.jsonl):
  * rules           — RuleParser (written from the development set only; the offline fallback)
  * frontier        — Anthropic Claude through the Messages API, answering with a JSON object constrained by structured outputs
  * frontier-first  — the platform configuration: the frontier model for every message, rules if it fails
  * hybrid-frontier — rules first; the frontier model only when the rules cannot complete the request
The v1 small local models (Qwen2.5 0.5B and 1.5B on CPU, results/slm*) are reported alongside as the earlier
comparison; they were measured on the same messages on 9-11 October 2026.

Usage:  python experiments/llm_eval.py [--noisy] [--model claude-sonnet-5-5]
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "experiments"))

from agentic_scm.models import llm  # noqa: E402
from agentic_scm.models.language import ClaudeParser, RuleParser, complete, timed_parse  # noqa: E402
from slm_eval import FIELDS, latency_summary, load, score  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--noisy", action="store_true")
    ap.add_argument("--model", default=None)
    a = ap.parse_args()
    test = REPO / "data" / "nl_orders" / ("test_noisy.jsonl" if a.noisy else "test.jsonl")
    out = REPO / "results" / ("llm_noisy" if a.noisy else "llm")
    out.mkdir(parents=True, exist_ok=True)
    if not llm.available():
        raise SystemExit("ANTHROPIC_API_KEY is not set (environment or .env)")
    rows = load(test)
    rp = RuleParser()
    rule_preds, rule_ms = zip(*[timed_parse(rp, r["text"]) for r in rows])
    cp = ClaudeParser(model=a.model)
    preds, ms, errors = [], [], 0
    for i, r in enumerate(rows):
        for attempt in range(3):
            try:
                p, t = timed_parse(cp, r["text"])
                break
            except Exception as exc:  # retry transient network errors; count persistent failures
                if attempt == 2:
                    print("error", r["id"], type(exc).__name__, exc)
                    p, t = {k: None for k in FIELDS}, 0.0
                    errors += 1
                time.sleep(2)
        preds.append(p)
        ms.append(t)
        if (i + 1) % 25 == 0:
            print(f"{i + 1}/{len(rows)}", flush=True)
    results = {"rules": {**score(rows, list(rule_preds)), **latency_summary(list(rule_ms))},
               "frontier": {**score(rows, preds), **latency_summary(ms), "errors": errors}}
    ff = [rule_preds[i] if (preds[i]["intent"] is None and errors and ms[i] == 0.0) else preds[i] for i in range(len(rows))]
    results["frontier-first"] = {**score(rows, ff), **latency_summary(ms)}
    hyb, hyb_ms, used = [], [], 0
    for i, r in enumerate(rows):
        rr = rule_preds[i]
        if complete(rr):
            hyb.append(rr)
            hyb_ms.append(rule_ms[i])
        else:
            s = dict(preds[i])
            for k in FIELDS[1:]:
                if s[k] is None and rr[k] is not None and s["intent"] == rr["intent"]:
                    s[k] = rr[k]
            hyb.append(s)
            hyb_ms.append(rule_ms[i] + ms[i])
            used += 1
    results["hybrid-frontier"] = {**score(rows, hyb), **latency_summary(hyb_ms), "model_share": used / len(rows)}
    v1 = REPO / "results" / ("slm_noisy" if a.noisy else "slm") / "slm_results.json"
    if v1.exists():
        old = json.loads(v1.read_text(encoding="utf-8"))
        results["_v1_local_models"] = {k: {kk: old[k][kk] for kk in ("intent_acc", "exact_match", "slot_f1", "p50_ms",
                                                                     "p95_ms")} for k in old if not k.startswith("_")}
    results["_meta"] = {"date": time.strftime("%Y-%m-%d %H:%M"), "model": cp._client.model, "n_test": len(rows),
                        "usage": cp._client.usage, "python": platform.python_version(),
                        "note": "latency includes the network round trip from the evaluation machine"}
    (out / "llm_results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    pred_rows = [{"id": r["id"], "lang": r["lang"], "text": r["text"], "gold": {k: r[k] for k in FIELDS},
                  "rules": rule_preds[i], "frontier": preds[i], "ms": ms[i]} for i, r in enumerate(rows)]
    (out / "llm_predictions.json").write_text(json.dumps(pred_rows, indent=1, ensure_ascii=False), encoding="utf-8")
    for k, v in results.items():
        if not k.startswith("_"):
            print(f"{k:16} intent={v['intent_acc']:.3f} exact={v['exact_match']:.3f} slotF1={v['slot_f1']:.3f} "
                  f"p50={v['p50_ms']:.0f}ms p95={v['p95_ms']:.0f}ms")


if __name__ == "__main__":
    main()
