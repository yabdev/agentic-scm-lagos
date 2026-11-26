"""Diagnostic: replenishment stops and order lines per stop, B0 against A1 (thesis Section 4.8).

Shops pay one delivery charge per stop. This counts, for one seed of the normal scenario, how many replenishment
stops each policy makes and how many order lines each stop carries, from the twin's own delivery events.

Usage: python experiments/diag_replen_stops.py [--seed 101] [--scenario normal]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from agentic_scm.agents.agents import make_controller  # noqa: E402
from agentic_scm.config import load_config  # noqa: E402
from agentic_scm.physical.twin import Twin  # noqa: E402


def count(policy: str, scenario: str, seed: int) -> dict:
    ctrl, sf = make_controller(policy, seed)
    tw = Twin(load_config(), ctrl, scenario=scenario, seed=seed, store_and_forward=sf)
    stops, lines = set(), 0
    publish = tw.bus.publish

    def watch(ev, now):
        nonlocal lines
        if ev.topic == "replen_delivered" and tw.recording():
            stops.add((ev.source, round(now, 3), ev.payload["retailer"]))
            lines += 1
        return publish(ev, now)

    tw.bus.publish = watch
    m = tw.run()
    return {"policy": policy, "stops": len(stops), "lines": lines, "lines_per_stop": round(lines / max(len(stops), 1), 2),
            "shop_delivery_charges_ngn": round(m["fees_ngn"] - m["consumer_delivery_ngn"])}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--scenario", default="normal")
    a = ap.parse_args()
    for p in ("B0", "A1"):
        print(count(p, a.scenario, a.seed))


if __name__ == "__main__":
    main()
