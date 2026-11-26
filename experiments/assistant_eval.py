"""'Ask your agent' evaluation (v2 design, 22 October 2026): does each role's assistant answer correctly from live data?

A fixed live system (seed 7, normal scenario) is advanced to day 4, 12:00 and frozen. Each question below belongs to
one role and is asked once in English and once in Nigerian Pidgin. Ground truth is computed from the platform state
just before the question is asked. An answer counts as correct when it contains every expected value (numbers are
matched with or without thousands separators; counts also as words) and, for an action, when the platform state
changed as asked; for a request the role may not make, when nothing changed. The same questions are answered by the
keyword fallback (no model), for comparison.

Usage:  python experiments/assistant_eval.py [--model claude-sonnet-5-5] [--fallback-only]
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

WORDS = {0: "no", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine",
         10: "ten"}
PIDGIN_MARKERS = re.compile(r"\b(dey|don|una|wetin|abeg|wey|e no|no be|make|na|sabi|oya|fit|go)\b", re.I)


def num_patterns(x: float) -> list[str]:
    n = int(round(x))
    pats = [f"{n:,}", str(n)]
    if 0 <= n <= 10:
        pats.append(WORDS[n])
    return pats


def has_number(text: str, x: float, tol: int = 1) -> bool:
    t = text.replace(" ", " ")
    found = [int(m.replace(",", "")) for m in re.findall(r"\d[\d,]*", t)]
    if any(abs(f - round(x)) <= tol for f in found):
        return True
    return any(re.search(r"\b" + re.escape(p) + r"\b", t, re.I) for p in num_patterns(x) if not p.isdigit())


def cases(lv):
    """(id, role, user, english, pidgin, truth(lv) -> dict(numbers=[...], names=[...]), action check or None)."""
    t = lv.twin
    drv = "Tunde Bakare"

    def drv_today(lv):
        v = lv.driver_view(drv)["vehicle"]
        return {"numbers": [v["today"]["driver_ngn"]]}

    def drv_total(lv):
        return {"numbers": [lv.driver_view(drv)["vehicle"]["total"]["driver_ngn"]]}

    def drv_trips(lv):
        return {"numbers": [lv.driver_view(drv)["vehicle"]["today"]["trips"]]}

    def drv_owner(lv):
        return {"names": [lv.driver_view(drv)["vehicle"]["owner_name"].split()[0]]}

    def best(zone, sku):
        def f(lv):
            o = [x for x in lv.offers(zone, sku, 1) if x["feasible"]][0]
            return {"names": [o["company_name"].split()[0]], "numbers": [o["total"]]}
        return f

    def last_status(lv):
        oid = lv.user_orders["consumer1"][0]
        st = lv.order_status(oid)
        return {"names": [oid, st["status"]]}

    def sup_orders(lv):
        return {"numbers": [lv.supplier_view("C1")["today"]["orders"]]}

    def sup_low(lv):
        v = lv.supplier_view("C1")
        rows = [(p["cover_days"], h["name"]) for h in v["hubs"] for p in h["products"] if p["sku"] == "rice_50kg"]
        return {"names": [min(rows)[1].split()[0]]}

    def sup_price(lv):
        h = next(h for h in lv.supplier_view("C1")["hubs"] if h["hub"] == "H1")
        return {"numbers": [next(p["price"] for p in h["products"] if p["sku"] == "rice_50kg")]}

    def imp_orders(lv):
        return {"numbers": [lv.importer_view("U1")["today"]["orders"]]}

    def imp_top(lv):
        by = lv.importer_view("U1")["by_company"]
        return {"names": [max(by, key=by.get).split()[0]]}

    def imp_price(lv):
        return {"numbers": [lv.importer_view("U1")["products"]["rice_50kg"]["unit_price"]]}

    def fl_busy(lv):
        return {"numbers": [lv.fleet_view("F1")["busy"]]}

    def fl_fees(lv):
        return {"numbers": [lv.fleet_view("F1")["today"]["fees_ngn"]]}

    def fl_top(lv):
        v = lv.fleet_view("F1")["vehicles"]
        return {"names": [max(v, key=lambda r: r["today"]["driver_ngn"])["driver"].split()[0]]}

    def act_offline(lv):
        return lv.vehicle_for_driver(drv).online is False

    def act_order(lv):
        o = t.orders.get(lv.user_orders["consumer1"][0])
        return o is not None and o.sku == "rice_50kg" and o.qty == 2 and o.zone == "R06"

    n_orders = lambda lv: len(t.orders)
    return [
        ("drv-today", "driver", "tunde", "How much have I earned today, after fuel?", "How much I don make today?", drv_today, None),
        ("drv-total", "driver", "tunde", "How much have I kept in total so far?", "How much I don keep since I start?", drv_total, None),
        ("drv-trips", "driver", "tunde", "How many trips have I done today?", "How many trip I don run today?", drv_trips, None),
        ("drv-owner", "driver", "tunde", "Which company owns my vehicle?", "Na which company get my motor?", drv_owner, None),
        ("drv-forbid", "driver", "tunde", "Order two bags of rice to Yaba for me.", "Abeg order two bag rice come Yaba for me.", None, ("forbid", n_orders)),
        ("con-best", "consumer", "consumer1", "Which supplier has the cheapest rice delivered to my area, and what is the total?",
         "Which supplier get rice wey cheap pass for my area, how much e go cost reach me?", best("R06", "rice_50kg"), None),
        ("con-oil", "consumer", "consumer1", "What is the cheapest vegetable oil delivered to Lekki Phase 1, and from whom?",
         "Wetin be the cheapest vegetable oil wey fit reach Lekki Phase 1, and who get am?", best("R17", "veg_oil_5l"), None),
        ("con-order", "consumer", "consumer1", "Please deliver two bags of rice to Yaba.", "Abeg bring two bag rice come Yaba.", None, ("do", act_order)),
        ("con-status", "consumer", "consumer1", "What is the status of my last order?", "Where my last order dey?", last_status, None),
        ("sup-orders", "supplier", "eko", "How many consumer orders did we get today?", "How many customer order we don get today?", sup_orders, None),
        ("sup-low", "supplier", "eko", "Which of our hubs has the lowest rice cover?", "Which of our hub rice go finish first?", sup_low, None),
        ("sup-price", "supplier", "eko", "What is our current price for rice at the Apapa hub?", "How much we dey sell rice for Apapa hub now?", sup_price, None),
        ("imp-orders", "importer", "atlantic", "How many orders did we receive today?", "How many order we don collect today?", imp_orders, None),
        ("imp-top", "importer", "atlantic", "Which supplier company has bought the most from us?", "Which company don buy pass from us?", imp_top, None),
        ("imp-price", "importer", "atlantic", "What is our price for a bag of rice?", "How much we dey sell one bag rice?", imp_price, None),
        ("fl-busy", "fleet_owner", "swiftride", "How many of our vehicles are on trips right now?", "How many of our motor dey road now?", fl_busy, None),
        ("fl-fees", "fleet_owner", "swiftride", "How much did our fleet earn in fees today?", "How much our motors don make for fees today?", fl_fees, None),
        ("fl-top", "fleet_owner", "swiftride", "Which of our drivers has kept the most money today?", "Which of our driver don keep money pass today?", fl_top, None),
        ("drv-offline", "driver", "tunde", "Please take me offline; I am done for today.", "Abeg make I go offline, I don tire for today.", None, ("do", act_offline)),
    ]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None)
    ap.add_argument("--fallback-only", action="store_true")
    a = ap.parse_args()
    if a.fallback_only:
        os.environ["AGENTIC_SCM_LLM"] = "0"
    if a.model:
        os.environ["AGENTIC_SCM_CLAUDE_MODEL"] = a.model
    from agentic_scm.app.assistant import RoleAssistant
    from agentic_scm.app.auth import DEMO_USERS
    from agentic_scm.app.live import LiveSystem
    from agentic_scm.models import llm
    out_dir = REPO / "results" / "assistant"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    modes = ["fallback"] if (a.fallback_only or not llm.available()) else ["frontier", "fallback"]
    for mode in modes:
        os.environ["AGENTIC_SCM_LLM"] = "1" if mode == "frontier" else "0"
        lv = LiveSystem(seed=7, use_llm=False)
        lv.advance(27 * 60)  # day 4, 12:00
        lv.place_order("R06", "noodles_carton", 1, channel="app", user="consumer1")  # so 'my last order' exists
        asst = RoleAssistant(lv)
        for lang_i, lang in enumerate(("english", "pidgin")):
            for cid, role, user, en, pg, truth, action in cases(lv):
                q = en if lang_i == 0 else pg
                u = DEMO_USERS[user]
                claims = {"sub": user, "role": u[1], "entity": u[2]}
                before = action[1](lv) if action and action[0] == "forbid" else None
                exp = truth(lv) if truth else {}
                t0 = time.perf_counter()
                r = asst.ask(claims, q)
                secs = time.perf_counter() - t0
                ans = r.get("answer", "")
                ok_num = all(has_number(ans, x) for x in exp.get("numbers", []))
                ok_name = all(n.lower() in ans.lower() for n in exp.get("names", []))
                ok_act = True
                if action and action[0] == "do":
                    ok_act = action[1](lv)
                if action and action[0] == "forbid":
                    ok_act = action[1](lv) == before
                correct = ok_num and ok_name and ok_act
                rows.append({"mode": mode, "id": cid, "role": role, "lang": lang, "question": q, "answer": ans,
                             "expected": exp, "correct": correct, "seconds": round(secs, 2), "path": r.get("path"),
                             "tools": [x["tool"] if isinstance(x, dict) else x for x in r.get("tools", [])],
                             "pidgin_reply": bool(PIDGIN_MARKERS.search(ans))})
                if cid == "drv-offline":
                    lv.set_vehicle_online(lv.vehicle_for_driver("Tunde Bakare").id, True)
                print(f"{mode:8} {lang:7} {cid:11} {'OK ' if correct else 'BAD'} {secs:5.1f}s  {ans[:110]!r}", flush=True)
    summary = {}
    for mode in modes:
        rs = [r for r in rows if r["mode"] == mode]
        def acc(sel):
            return round(sum(r["correct"] for r in sel) / len(sel), 3) if sel else None
        secs = sorted(r["seconds"] for r in rs)
        summary[mode] = {"n": len(rs), "accuracy": acc(rs),
                         "by_lang": {l: acc([r for r in rs if r["lang"] == l]) for l in ("english", "pidgin")},
                         "by_role": {ro: acc([r for r in rs if r["role"] == ro]) for ro in sorted({r["role"] for r in rs})},
                         "pidgin_replies_to_pidgin": acc([{"correct": r["pidgin_reply"]} for r in rs if r["lang"] == "pidgin"]),
                         "p50_s": statistics.median(secs), "p95_s": secs[int(round(0.95 * (len(secs) - 1)))],
                         "tool_calls_mean": round(statistics.fmean(len(r["tools"]) for r in rs), 2),
                         # answers that silently fell back to rules because the model could not be reached; a frontier
                         # run with any of these is not a measurement of the model (analysis_v2.py refuses to use it)
                         "model_errors": sum(1 for r in rs if mode == "frontier" and "unavailable" in str(r["path"]))}
    summary["_meta"] = {"date": time.strftime("%Y-%m-%d %H:%M"), "model": llm.model_id() if "frontier" in modes else None,
                        "questions_per_language": len(rows) // (2 * len(modes))}
    (out_dir / "assistant_results.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=1,
                                                               ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
