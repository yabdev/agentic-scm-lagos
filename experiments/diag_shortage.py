"""Diagnostic: trace one shop's walk-in shortages under a policy (thesis Section 4.2.3).

This is the diagnostic that found the replenishment-capacity defect on 4 November 2026: under A1, a 75-unit
replenishment of sachet water for Alaba (R05) sat pending at the Mile 2 hub (whose largest vehicle is a 70-unit van)
for the rest of the run while the hub had stock, so the shop ran out. It prints, for one shop and one seed, the
replenishment jobs created and delivered, the time the shop spent with each product at zero, and the pending
replenishment at the serving hub.

Usage: python experiments/diag_shortage.py [--policy A1] [--seed 111] [--shop R05] [--scenario normal]
"""

from __future__ import annotations

import argparse
import collections
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from agentic_scm.agents.agents import make_controller  # noqa: E402
from agentic_scm.config import load_config  # noqa: E402
from agentic_scm.physical.twin import MIN_PER_DAY, Twin  # noqa: E402


def trace(policy: str, seed: int, shop: str, scenario: str) -> None:
    ctrl, sf = make_controller(policy, seed)
    tw = Twin(load_config(), ctrl, scenario=scenario, seed=seed, store_and_forward=sf)
    created, delivered, zero = collections.Counter(), collections.Counter(), collections.Counter()
    hubs = collections.Counter()
    pending_max = collections.Counter()
    create = tw.create_replen

    def cr(hub, retailer, sku, qty, reason=""):
        job = create(hub, retailer, sku, qty, reason)
        if retailer == shop:
            created[sku] += qty
            hubs[hub] += 1
        return job

    tw.create_replen = cr
    publish = tw.bus.publish

    def watch(ev, now):
        if ev.topic == "replen_delivered" and ev.payload["retailer"] == shop:
            delivered[ev.payload["sku"]] += ev.payload["qty"]
        return publish(ev, now)

    tw.bus.publish = watch

    def sampler():
        while True:
            yield tw.env.timeout(MIN_PER_DAY / 4)
            for sku, v in tw.stock[shop].items():
                if v <= 0:
                    zero[sku] += 1
            for h in tw.pending:
                for j in tw.pending[h]:
                    if j.kind == "replen" and j.dest == shop:
                        pending_max[(h, j.sku)] = max(pending_max[(h, j.sku)], round(j.qty, 1))

    tw.env.process(sampler())
    m = tw.run()
    print(f"{policy} seed {seed} {scenario}: shop {shop} lost {sum(m['lost_by_node_day'][shop]):.0f} walk-in units; "
          f"network fill rate {100 * m['fill_rate']:.2f}%")
    print("  serving hubs:", dict(hubs))
    print("  replenishment created / delivered by product:",
          {s: (round(created[s]), round(delivered[s])) for s in sorted(created)})
    print("  quarter-days with the product at zero on the shelf:", dict(zero))
    print("  largest replenishment left pending at a hub (hub, product -> units):", dict(pending_max))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default="A1")
    ap.add_argument("--seed", type=int, default=111)
    ap.add_argument("--shop", default="R05")
    ap.add_argument("--scenario", default="normal")
    a = ap.parse_args()
    for p in ([a.policy] if a.policy != "both" else ["B0", "A1"]):
        trace(p, a.seed, a.shop, a.scenario)


if __name__ == "__main__":
    main()
