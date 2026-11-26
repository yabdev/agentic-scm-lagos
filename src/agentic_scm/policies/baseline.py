"""Non-agentic baseline (B0): the experimental control.

The baseline represents a conventional, centrally run but non-intelligent operation:

* static reorder-point/order-up-to (s, S) replenishment from historical mean and standard deviation of demand,
  with no forecasting and no awareness of the event calendar; hubs always restock from the importer with the
  cheapest catalogue price;
* each consumer order is served from the statically nearest hub at that hub's list price; there is no reassignment
  when a hub is offline or out of stock;
* first-come, first-served dispatch, one stop per trip, to the first idle vehicle that can carry the load (no
  bidding: the vehicle is paid its own rate);
* static planning times (free-flow x 1.5) with no live traffic awareness.

The baseline uses the same twin, the same review times (07:00 and 13:00), the same safety factor and the same
lead-time assumptions as the agentic system, so that differences come from the decision logic.
"""

from __future__ import annotations

import math


from ..physical.twin import ConsumerOrder, Twin

Z = 1.65            # service factor shared with the agentic Inventory Agent
L_RETAIL = 0.5      # days, hub -> retailer delivery lead time (same/next half-day)
R_RETAIL = 0.5      # days, two reviews per day
R_HUB = 1.0         # days, hubs reviewed once a day


def retail_levels(rate: float, sigma: float) -> tuple[float, float]:
    p = L_RETAIL + R_RETAIL
    s = rate * p + Z * sigma * math.sqrt(p)
    return s, s + rate * R_RETAIL


def hub_levels(rate: float, sigma: float, lead_mean: float, lead_sd: float) -> tuple[float, float]:
    p = lead_mean + R_HUB
    s = rate * p + Z * math.sqrt(p * sigma ** 2 + (rate * lead_sd) ** 2)
    return s, s + rate * R_HUB


class BaselineController:
    name = "B0"
    dispatch_interval_min = 15

    buyer = None  # optional callable(hub, sku, qty, position, rate) -> seller (used by the A1-noForecast ablation)

    def attach(self, twin: Twin) -> None:
        self.t = twin
        lead = {s: twin.lead_params(twin.default_seller[s]) for s in twin.skus}
        self.levels = {}
        hub_rate = {h: {s: 0.0 for s in twin.skus} for h in twin.hubs}
        hub_var = {h: {s: 0.0 for s in twin.skus} for h in twin.hubs}
        for i, r in enumerate(twin.retailers):
            for j, s in enumerate(twin.skus):
                hist = twin.hist_demand[i, j]
                mu, sd = float(hist.mean()), float(hist.std(ddof=1))
                self.levels[(r, s)] = retail_levels(mu, sd)
                hub_rate[twin.home_hub[r]][s] += mu
                hub_var[twin.home_hub[r]][s] += sd ** 2
        for (h, s), u in twin.hist_consumer_units.items():
            hub_rate[h][s] += u
            hub_var[h][s] += u  # Poisson-like variance for consumer units
        self.hub_rate = hub_rate
        self.hub_levels = {(h, s): hub_levels(hub_rate[h][s], math.sqrt(hub_var[h][s]), lead[s]["mean"], lead[s]["sd"])
                           for h in twin.hubs for s in twin.skus}

    def review(self, day: int, hour: int) -> None:
        t = self.t
        for r in t.retailers:
            for s in t.skus:
                lo, hi = self.levels[(r, s)]
                pos = t.view[r][s] + t.pipeline[r][s]
                if pos <= lo:
                    t.create_replen(t.home_hub[r], r, s, math.ceil(hi - pos))
        if hour == t.raw["hubs"]["review_hour"]:
            for h in t.hubs:
                for s in t.skus:
                    lo, hi = self.hub_levels[(h, s)]
                    pos = t.hub_stock[h][s] + t.supplier_pipeline[h][s] - t.pending_qty(h, s)
                    if pos <= lo:
                        qty = math.ceil(hi - pos)
                        seller = self.buyer(h, s, qty, pos, self.hub_rate[h][s]) if self.buyer else None
                        t.place_supplier_order(h, s, qty, seller)

    def on_consumer_order(self, order: ConsumerOrder) -> None:
        self.t.create_consumer_job(self.t.cfg.nearest_hub(order.zone), order)

    def dispatch(self, hub: str, now: float) -> None:
        t = self.t
        jobs = sorted(t.pending[hub], key=lambda j: j.created)
        cons_v = sorted(t.idle_vehicles(hub, "consumer"), key=lambda v: v.capacity)
        for job in [j for j in jobs if j.kind == "consumer"]:
            if t.hub_stock[hub][job.sku] < job.qty:
                continue
            for v in cons_v:
                if job.load(t.cfg) <= v.capacity and t.start_trip(v, [(job.dest, [job])]):
                    cons_v.remove(v)
                    break
        # Replenishment: one destination per trip (all pending lines for that retailer), first come first served.
        rep_v = sorted(t.idle_vehicles(hub, "replenishment"), key=lambda v: -v.capacity)
        by_dest: dict[str, list] = {}
        for job in jobs:
            if job.kind == "replen" and t.hub_stock[hub][job.sku] > 0:
                by_dest.setdefault(job.dest, []).append(job)
        for dest, group in by_dest.items():
            if not rep_v:
                break
            if t.start_trip(rep_v[0], [(dest, group)]):
                rep_v.pop(0)

    def on_node_status(self, node: str, online: bool, now: float) -> None:
        return None
