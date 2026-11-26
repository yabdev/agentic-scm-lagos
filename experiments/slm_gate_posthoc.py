"""Post-hoc analysis (added after the RQ4 results were seen; not part of the frozen protocol).

The hybrid parser accepts the rule parser's output whenever it is *complete* in the minimal sense used by the
live system (an order needs a product; a stock query needs a product or a place). On the typo-perturbed set
many such outputs were complete but wrong. This script asks how a stricter acceptance gate would have changed
the hybrid: rules are accepted only when every slot needed to execute the request without a follow-up question
is filled (order: product, quantity and zone; stock query: product and zone; tracking or cancelling: order id).

No model is re-run: the hybrid is recomputed from the logged per-message outputs of the rules and of each SLM
in results/slm and results/slm_noisy, exactly as experiments/slm_eval.py computes the original hybrid.

Usage: python experiments/slm_gate_posthoc.py   ->  results/slm_gate_posthoc.json
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "experiments"))

from agentic_scm.models.language import complete, executable as strict  # noqa: E402
from slm_eval import FIELDS, load, score  # noqa: E402


def hybrid(rows, rule_preds, rule_ms, slm, gate):
    preds, ms, used = [], [], 0
    for i, _ in enumerate(rows):
        rr = rule_preds[i]
        if gate(rr):
            preds.append(rr)
            ms.append(rule_ms[i])
            continue
        s = dict(slm["preds"][i])
        for k in FIELDS[1:]:
            if s[k] is None and rr[k] is not None and s["intent"] == rr["intent"]:
                s[k] = rr[k]
        preds.append(s)
        ms.append(rule_ms[i] + slm["ms"][i])
        used += 1
    return preds, ms, used


def main() -> None:
    out = {}
    for label, folder, test in (("clean", "slm", "test.jsonl"), ("noisy", "slm_noisy", "test_noisy.jsonl")):
        rows = load(REPO / "data" / "nl_orders" / test)
        preds = json.loads((REPO / "results" / folder / "slm_predictions.json").read_text(encoding="utf-8"))
        rule_preds = [p["rules"] for p in preds]
        rule_ms = [0.0] * len(rows)  # rule time is below 1 ms and is ignored here
        for model in ("slm-0.5b", "slm-1.5b"):
            raw = json.loads((REPO / "results" / folder / f"{model}_raw.json").read_text(encoding="utf-8"))
            for gname, gate in (("minimal", complete), ("strict", strict)):
                p, ms, used = hybrid(rows, rule_preds, rule_ms, raw, gate)
                s = score(rows, p)
                out[f"{label}_{gname}_{model}"] = {
                    "intent_acc": s["intent_acc"], "exact_match": s["exact_match"], "slot_f1": s["slot_f1"],
                    "slm_share": used / len(rows), "p50_ms": statistics.median(ms),
                    "p95_ms": sorted(ms)[int(0.95 * (len(ms) - 1))],
                }
    (REPO / "results" / "slm_gate_posthoc.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    for k, v in out.items():
        print(f"{k:28} intent={v['intent_acc']:.3f} exact={v['exact_match']:.3f} F1={v['slot_f1']:.3f} "
              f"slm_share={v['slm_share']:.3f} p50={v['p50_ms']:.0f} p95={v['p95_ms']:.0f}")


if __name__ == "__main__":
    main()
