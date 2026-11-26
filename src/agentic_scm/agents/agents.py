"""Layer 7 — Agentic layer: a marketplace of agents coordinated by an Orchestrator.

Each role in the supply chain has an agent that acts on its behalf:

* **Consumer Agent** — buys for each consumer: asks the Orchestrator for offers and takes the cheapest total
  (goods + delivery) that can still arrive on time.
* **Supplier Agent** (one per supplier company) — sets the company's prices at each of its hubs from stock cover,
  and restocks each hub from the importer or manufacturer that is cheapest while still arriving in time.
* **Importer Agent** (one per importer, manufacturer or aggregator) — quotes a price and a lead time.
* **Inventory Agent** — the demand-forecasting service the suppliers use: it sets reorder levels for shops and
  hubs from LightGBM forecasts.
* **Fleet Agent** — plans multi-stop routes per hub with OR-Tools.
* **Driver Agent** (one per vehicle) — bids for each planned route at its own rate; the lowest bid wins.
* **Orchestrator** — every agent connects through it: it collects offers and quotes (a contract-net round: call
  for proposals, bids, award), awards routes, and moves orders away from hubs that go offline or run out.

Each agent follows a perceive -> reason -> act loop and records every decision with its reasons, so that the
Layer 5 explanation functions can justify it. Design rule (after Dhar, 2025): agents choose *policies and plans*
with models; deterministic platform actions execute them. The language model is used for language tasks (order
intake, questions and explanations) only, so a model failure cannot corrupt stock, prices or dispatch state.

Flags reproduce the experimental conditions: ``use_forecast`` (forecast-driven reorder levels), ``coordinate``
(cross-hub source selection and reallocation), ``price`` (price-optimising marketplace behaviour: price-based
offers, dynamic pricing, importer choice and contract-net awards). Store-and-forward is a Layer 2 flag on the twin.
"""

from __future__ import annotations

import math
from collections import defaultdict, deque

import numpy as np

from ..models.forecast import GlobalForecaster
from ..models.routing import DEFAULT_TIME_CAP_MS, SOLVE_STATS, Stop, VehicleSpec, solve_vrp
from ..physical.twin import MIN_PER_DAY, ConsumerOrder, Job, Twin
from ..policies.baseline import R_HUB, hub_levels, retail_levels


class Agent:
    name = "agent"

    def __init__(self, twin: Twin):
        self.t = twin
        self.memory: deque = deque(maxlen=500)

    def remember(self, action: str, **reason) -> None:
        self.memory.append({"t": round(self.t.env.now, 1), "action": action, **reason})
        self.t.log_decision(self.name, action, reason)


def _hub_name(t: Twin, h: str) -> str:
    return t.cfg.nodes[h].name


def _plan_key(plan) -> tuple:
    """Canonical order of planned routes: most jobs first, then by stops and job ids (never by solver labels)."""
    return (-sum(len(js) for _, js in plan), [n for n, _ in plan], [j.id for _, js in plan for j in js])


def _company_name(t: Twin, c: str) -> str:
    return t.raw["market"]["suppliers"][c]["name"]


def _seller_name(t: Twin, u: str) -> str:
    return t.raw["market"]["upstream"][u]["name"]


class ImporterAgent(Agent):
    """An importer, manufacturer or produce aggregator: quotes its price and lead time for a product."""

    name = "importer"

    def __init__(self, twin: Twin, seller: str):
        super().__init__(twin)
        self.seller = seller
        self.spec = twin.raw["market"]["upstream"][seller]

    def quote(self, sku: str, qty: float) -> dict | None:
        if sku not in self.spec["sells"]:
            return None
        lt = self.spec["lead_time_days"]
        unit = self.t.base_price[sku] * float(self.spec["sells"][sku])
        return {"seller": self.seller, "name": self.spec["name"], "unit": unit, "total": unit * qty,
                "lead_mean": lt["mean"], "lead_sd": lt["sd"], "lead_p90": lt["mean"] + 1.2816 * lt["sd"]}


class DriverAgent(Agent):
    """Acts for one driver: bids for a planned route at the driver's own rate on the posted tariff."""

    name = "driver"

    def __init__(self, twin: Twin, vehicle):
        super().__init__(twin)
        self.v = vehicle

    def bid(self, hub: str, stops: list[str]) -> float:
        t = self.t
        return sum(t.tariff(self.v.vtype, t.cfg.km(hub, n), self.v.rate) for n in stops)


class InventoryAgent(Agent):
    """Keeps retailer shelves and hub stock at forecast-driven levels (the suppliers' forecasting service)."""

    name = "inventory"

    def __init__(self, twin: Twin, use_forecast: bool = True, retrain_every: int = 7, seed: int = 0,
                 max_error_scale: float | None = None, observed_flow: bool = True):
        super().__init__(twin)
        self.use_forecast = use_forecast
        self.observed_flow = observed_flow
        # None = the unbounded error scaling of the v1 design. A number bounds it and floors the recent level at one
        # unit a day (the bounded rule adopted after the v1 real-demand check, Section 4.10).
        self.max_error_scale = max_error_scale
        self.retrain_every = retrain_every
        self.series = [(r, s) for r in twin.retailers for s in twin.skus]
        self.sid = {k: i for i, k in enumerate(self.series)}
        H, D = twin.hist_days, twin.days
        self.dow = np.concatenate([twin.hist_dow, twin.sim_dow, np.arange(D, D + 10) % 7])
        self.event = np.concatenate([twin.hist_event, twin.sim_event, np.zeros(10, dtype=bool)])
        self.fc = GlobalForecaster(horizons=(1, 2, 3, 4, 5), seed=seed)
        self.rates: dict[tuple[str, str], tuple[float, float, float]] = {}
        self.hub_daily: dict[tuple[str, str], float] = {}
        self.hub_target: dict[tuple[str, str], float] = {}   # planned average on-hand stock at each hub
        self.static = None
        self.buyer = None  # callable(hub, sku, qty, position, rate) -> seller id; set by the controller
        hist = twin.hist_demand.reshape(len(self.series), H)
        if use_forecast:
            self.fc.fit(hist, self.dow, self.event)
            ev = twin.hist_event
            self.event_uplift = float(hist[:, ev].mean() / max(hist[:, ~ev].mean(), 1e-9))
        else:
            from ..policies.baseline import BaselineController
            self.static = BaselineController()
            self.static.attach(twin)
            self.static.buyer = lambda h, s, q, pos, rate: self.buyer(h, s, q, pos, rate) if self.buyer else None
        self._fitted_day = 0

    def _Y(self) -> np.ndarray:
        return np.array([self.t.sales_history[k] for k in self.series], dtype=float)

    def _refresh(self, day: int) -> None:
        Y = self._Y()
        if day - self._fitted_day >= self.retrain_every:
            self.fc.fit(Y, self.dow, self.event)
            self._fitted_day = day
            self.remember("retrain_forecaster", day=day, rows=int(Y.size))
        origin = Y.shape[1] - 1  # yesterday in the combined timeline
        F = self.fc.predict_many(Y, self.dow, self.event, origin, list(self.sid.values()), (1, 2, 3, 4, 5))
        level = Y[:, -28:].mean(axis=1)
        for k, i in self.sid.items():
            rate = float(F[i, :2].mean())            # retailer protection window: today and tomorrow
            ahead = float(F[i, :4].mean())           # hub protection window: supplier lead time + review
            # Forecast errors grow with the demand level (gamma-Poisson demand), so the error scale
            # estimated on ordinary days is scaled up when the forecast rate is above the recent level.
            sig = self.fc.sigma.get(i, float(np.sqrt(max(rate, 1.0))))
            if self.max_error_scale is None:
                sig *= max(1.0, rate / max(float(level[i]), 1e-6))
            else:
                sig *= min(max(1.0, rate / max(float(level[i]), 1.0)), self.max_error_scale)
            self.rates[k] = (rate, sig, ahead)

    def consumer_flow(self, h: str, s: str, day: int) -> float:
        """Consumer units a hub ships per day: observed over the last 7 ordinary days once available.

        Offers are chosen by price and delivery time, so a hub's consumer demand is not simply that of its nearest
        zones; the agent learns it from what the hub actually shipped."""
        t = self.t
        if self.observed_flow and day >= 3:
            days = [d for d in range(max(0, day - 7), day) if not t.event_flag(d)]
            if days:
                return float(np.mean([t.cons_out[(h, s)].get(d, 0.0) for d in days]))
        return t.hist_consumer_units[(h, s)]

    def review(self, day: int, hour: int) -> None:
        t = self.t
        if self.static is not None:
            self.static.review(day, hour)
            return
        if hour == t.raw["hubs"]["review_hour"] or not self.rates:
            self._refresh(day)
        hub_rate = defaultdict(float)
        hub_var = defaultdict(float)
        for (r, s), (rate, sig, ahead) in self.rates.items():
            lo, hi = retail_levels(rate, sig)
            pos = t.view[r][s] + t.pipeline[r][s]
            hub_rate[(t.home_hub[r], s)] += ahead
            hub_var[(t.home_hub[r], s)] += sig ** 2
            if pos <= lo:
                qty = math.ceil(hi - pos)
                t.create_replen(t.home_hub[r], r, s, qty)
                self.remember("replenish", retailer=r, retailer_name=t.cfg.nodes[r].name, sku=s, qty=qty,
                              position=round(pos, 1), reorder_point=round(lo, 1), forecast_rate=round(rate, 2))
        if hour != t.raw["hubs"]["review_hour"]:
            return
        for h in t.hubs:
            for s in t.skus:
                lt = t.lead_params(t.default_seller[s])
                days_ahead = list(range(day, day + int(lt["mean"] + R_HUB) + 1))
                event_share = sum(t.event_flag(d) for d in days_ahead) / len(days_ahead)
                cons = self.consumer_flow(h, s, day) * (1.0 + (self.event_uplift - 1.0) * event_share)
                rate = hub_rate[(h, s)] + cons
                self.hub_daily[(h, s)] = rate
                lo, hi = hub_levels(rate, math.sqrt(hub_var[(h, s)] + cons), lt["mean"], lt["sd"])
                # expected average on-hand stock under the (s, S) rule: safety stock plus half a review cycle's demand
                self.hub_target[(h, s)] = max(lo - rate * (lt["mean"] + R_HUB), 0.0) + rate * R_HUB
                pos = t.hub_stock[h][s] + t.supplier_pipeline[h][s] - t.pending_qty(h, s)
                if pos <= lo:
                    qty = math.ceil(hi - pos)
                    seller = self.buyer(h, s, qty, pos, rate) if self.buyer else None
                    t.place_supplier_order(h, s, qty, seller)
                    self.remember("supplier_order", hub=h, hub_name=_hub_name(t, h), sku=s, qty=qty,
                                  position=round(pos, 1), reorder_point=round(lo, 1), event_ahead=event_share > 0,
                                  seller=seller or t.default_seller[s],
                                  seller_name=_seller_name(t, seller or t.default_seller[s]))

    def minutes_to_stockout(self, job: Job) -> float:
        """Shared with the Fleet Agent: urgency of a replenishment line from forecast demand and current stock."""
        t = self.t
        trading = (t.close_h - t.open_h) * 60.0
        if self.static is not None or (job.dest, job.sku) not in self.rates:
            rate = t.mean_daily(job.dest, job.sku)
        else:
            rate = self.rates[(job.dest, job.sku)][0]
        cover = max(t.view[job.dest][job.sku], 0.0) / max(rate, 1e-6) * trading
        return float(min(max(cover, 60.0), 600.0))

    def explain_forecast(self, retailer: str, sku: str) -> dict:
        """TreeSHAP contributions for tomorrow's forecast of one series (Layer 5 XAI)."""
        Y = self._Y()
        return self.fc.explain(Y, self.dow, self.event, Y.shape[1] - 1, self.sid[(retailer, sku)])


class SupplierAgent(Agent):
    """Acts for one supplier company: prices its hubs' stock and restocks from the best upstream quote."""

    name = "supplier"

    def __init__(self, twin: Twin, company: str, orchestrator: "Orchestrator", price: bool = True):
        super().__init__(twin)
        self.company = company
        self.hubs = list(twin.raw["market"]["suppliers"][company]["hubs"])
        self.orch = orchestrator
        self.price = price
        self.dp = twin.raw["market"]["dynamic_pricing"]

    def daily_rate(self, h: str, s: str, inventory: InventoryAgent | None) -> float:
        if inventory is not None and (h, s) in inventory.hub_daily:
            return inventory.hub_daily[(h, s)]
        return self.t.hub_mean[h][s]

    def target_days(self, h: str, s: str, inventory: InventoryAgent | None, rate: float) -> float:
        """Planned stock cover in days: the average on-hand stock the hub's reorder rule is expected to hold."""
        if inventory is not None and (h, s) in inventory.hub_target:
            return max(inventory.hub_target[(h, s)] / rate, 0.5)
        return float(self.dp["target_cover_days"])

    def reprice(self, inventory: InventoryAgent | None) -> None:
        """Dynamic pricing: discount stock above its planned level, charge more for stock that is running short.

        The multiplier is 1 (list price) when stock cover equals the planned cover, and moves linearly with the gap,
        within a floor and a cap, so that price signals steer consumers towards hubs that can serve them."""
        if not self.price:
            return
        t = self.t
        for h in self.hubs:
            for s in t.skus:
                rate = max(self.daily_rate(h, s, inventory), 1e-6)
                cover = max(t.hub_available(h, s), 0.0) / rate
                target = self.target_days(h, s, inventory, rate)
                m = 1.0 + self.dp["sensitivity"] * (1.0 - cover / target)
                m = round(min(max(m, self.dp["floor"]), self.dp["cap"]), 3)
                if abs(m - t.price_mult[h][s]) >= 0.02:
                    self.remember("reprice", company=self.company, company_name=_company_name(t, self.company), hub=h,
                                  hub_name=_hub_name(t, h), sku=s, old=t.price_mult[h][s], new=m,
                                  cover_days=round(cover, 1), target_days=round(target, 1),
                                  new_price=round(t.list_price(h, s) * m, -1))
                t.price_mult[h][s] = m

    def restock(self, h: str, s: str, qty: float, position: float, rate: float) -> str | None:
        """Choose the importer: the cheapest quote that is likely (90%) to arrive before the position runs out;
        if none can, the fastest. Without price optimisation, the default (cheapest catalogue) seller."""
        if not self.price:
            return None
        t = self.t
        quotes = self.orch.upstream_quotes(s, qty)
        cover = max(position, 0.0) / max(rate, 1e-6)
        ok = [q for q in quotes if q["lead_p90"] <= cover]
        pick = min(ok, key=lambda q: (q["unit"], q["lead_mean"])) if ok else min(quotes, key=lambda q: q["lead_mean"])
        cheapest = min(quotes, key=lambda q: q["unit"])
        self.remember("buy_stock", company=self.company, company_name=_company_name(t, self.company), hub=h,
                      hub_name=_hub_name(t, h), sku=s, qty=qty, seller=pick["seller"], seller_name=pick["name"],
                      unit=round(pick["unit"]), cheapest=cheapest["name"], cheapest_unit=round(cheapest["unit"]),
                      cover_days=round(cover, 1), lead_p90=round(pick["lead_p90"], 1),
                      cheapest_lead_p90=round(cheapest["lead_p90"], 1), quotes=len(quotes))
        return pick["seller"]


class ConsumerAgent(Agent):
    """Buys for each consumer: chooses the offer (supplier hub) and locks the price and delivery quote."""

    name = "consumer"

    def __init__(self, twin: Twin, orchestrator: "Orchestrator", coordinate: bool = True, price: bool = True):
        super().__init__(twin)
        self.orch = orchestrator
        self.coordinate = coordinate
        self.price = price

    def choose_hub(self, order: ConsumerOrder) -> tuple[str, dict]:
        t = self.t
        if not self.coordinate:
            return t.cfg.nearest_hub(order.zone), {"rule": "nearest hub"}
        offers = self.orch.offers(order)
        if not offers:
            return t.cfg.nearest_hub(order.zone), {"rule": "no online hub with stock; nearest hub backlog"}
        if not self.price:
            best = min(offers, key=lambda o: o["eta"])
            return best["hub"], {"rule": "min ETA among online hubs with stock",
                                 "eta_scores": {o["hub"]: round(o["eta"], 1) for o in offers}}
        feasible = [o for o in offers if o["feasible"]]
        if feasible:
            best = min(feasible, key=lambda o: (o["total"], o["eta"]))
            rule = "cheapest total among offers that can arrive on time"
        else:
            best = min(offers, key=lambda o: o["eta"])
            rule = "no offer can arrive on time; fastest offer"
        order.company, order.unit_price, order.quote_delivery = best["company"], best["unit_price"], best["delivery"]
        ranked = sorted(offers, key=lambda o: o["total"])
        nxt = next((o for o in ranked if o["hub"] != best["hub"]), None)
        return best["hub"], {"rule": rule, "company_name": best["company_name"], "hub_name": best["hub_name"],
                             "total": round(best["total"]), "eta_min": round(best["eta"]), "offers": len(offers),
                             "next_name": nxt["company_name"] + " – " + nxt["hub_name"] if nxt else None,
                             "next_total": round(nxt["total"]) if nxt else None}

    def on_order(self, order: ConsumerOrder) -> Job:
        h, why = self.choose_hub(order)
        job = self.t.create_consumer_job(h, order)
        self.remember("assign_order", order=order.id, hub=h, zone=order.zone, zone_name=self.t.cfg.nodes[order.zone].name,
                      sku=order.sku, qty=order.qty, **why)
        return job


class FleetAgent(Agent):
    """Plans multi-stop routes per hub with live travel times; the Orchestrator awards each route to a driver."""

    name = "fleet"

    def __init__(self, twin: Twin, orchestrator: "Orchestrator", time_limit_ms: int = DEFAULT_TIME_CAP_MS, urgency=None,
                 replen_max_route: float = 240, award: bool = True):
        super().__init__(twin)
        self.orch = orchestrator
        self.award = award
        self.time_limit_ms = time_limit_ms
        self.replen_max_route = replen_max_route
        self.urgency = urgency  # callable(job) -> minutes until the destination is expected to run out
        self.service = twin.raw["network"]["service_time_min"]
        self.max_cap = max(twin.raw["fleet"]["capacity_units"][v] for v in twin.raw["fleet"]["roles"]["replenishment"])

    def _plan(self, hub: str, jobs: list[Job], vehicles, max_route: float) -> int:
        t, now = self.t, self.t.env.now
        def due(j: Job):
            if j.due is not None:
                return j.due - now
            return self.urgency(j) if self.urgency else None
        # A stop's load is capped at the largest vehicle available at this hub, not the largest in the network: a
        # replenishment job bigger than every vehicle here would otherwise never fit a route and would wait forever.
        # start_trip loads what fits and leaves the rest of the job pending for the next cycle.
        cap = max(v.capacity for v in vehicles)
        stops = [Stop(j.dest, min(j.load(t.cfg), cap), due(j), j) for j in jobs]
        specs = [VehicleSpec(v, v.capacity, v.vtype) for v in vehicles]
        capped = SOLVE_STATS["cap_reached"]
        routes = solve_vrp(hub, stops, specs, lambda a, b, vt: t.expected_minutes(a, b, now, vt), self.service,
                           max_route_min=max_route, time_limit_ms=self.time_limit_ms)
        t.m["router_calls"] += 1
        t.m["router_cap_reached"] += SOLVE_STATS["cap_reached"] - capped
        plans = []
        for vi, seq in routes:
            plan: list[tuple[str, list[Job]]] = []
            for si in seq:
                node, job = stops[si].node, stops[si].ref
                if plan and plan[-1][0] == node:
                    plan[-1][1].append(job)
                else:
                    plan.append((node, [job]))
            plans.append((specs[vi].ref, plan))
        # Idle vehicles of one type at one hub are interchangeable (same place, capacity and speed), so the solver's
        # choice between them carries no information. Give the routes to them in a canonical order, so that the
        # outcome cannot depend on how the solver labels identical vehicles (exact reproducibility across processes).
        pool: dict[str, list] = defaultdict(list)
        for veh, _ in plans:
            pool[veh.vtype].append(veh)
        for vt in pool:
            pool[vt].sort(key=lambda v: v.id)
        plans = [(pool[veh.vtype].pop(0), plan)
                 for veh, plan in sorted(plans, key=lambda p: (p[0].vtype,) + _plan_key(p[1]))]
        if self.award:
            plans = self.orch.award_routes(hub, plans, vehicles)
        started = 0
        for veh, plan in plans:
            if t.start_trip(veh, plan):
                started += 1
                self.remember("dispatch", hub=hub, hub_name=_hub_name(t, hub), vehicle=veh.id, driver=veh.driver,
                              stops=[n for n, _ in plan], jobs=sum(len(js) for _, js in plan))
        return started

    def dispatch(self, hub: str, now: float) -> None:
        t = self.t
        cons = [j for j in t.pending[hub] if j.kind == "consumer" and t.hub_stock[hub][j.sku] >= j.qty]
        veh = t.idle_vehicles(hub, "consumer")
        if cons and veh:
            self._plan(hub, cons, veh, max_route=240)
        rep = [j for j in t.pending[hub] if j.kind == "replen" and t.hub_stock[hub][j.sku] > 0]
        veh = t.idle_vehicles(hub, "replenishment")
        if rep and veh:
            self._plan(hub, rep, veh, max_route=self.replen_max_route)


class Orchestrator(Agent):
    """The hub every agent connects to: runs offer and quote rounds, awards routes, and reallocates work."""

    name = "orchestrator"

    def __init__(self, twin: Twin, coordinate: bool = True, wait_threshold_min: float = 30):
        super().__init__(twin)
        self.coordinate = coordinate
        self.wait_threshold = wait_threshold_min
        self.importers = {u: ImporterAgent(twin, u) for u in twin.raw["market"]["upstream"]}
        self.drivers = {v.id: DriverAgent(twin, v) for v in twin.vehicles}
        self.feasibility = float(twin.raw["market"]["feasibility_share"])

    # ---- contract-net rounds
    def offers(self, order: ConsumerOrder) -> list[dict]:
        """Call for proposals to every online supplier hub with stock: price, delivery quote and delivery estimate."""
        t, now = self.t, self.t.env.now
        out = []
        for h in t.hubs:
            if not t.hub_online(h) or t.hub_available(h, order.sku) < order.qty:
                continue
            queue = sum(1 for j in t.pending[h] if j.kind == "consumer")
            eta = t.expected_minutes(h, order.zone, now, "motorcycle") + 6.0 * queue
            unit = t.price(h, order.sku)
            delivery = t.delivery_quote(h, order.zone, order.sku, order.qty)
            c = t.company_of[h]
            out.append({"hub": h, "hub_name": _hub_name(t, h), "company": c, "company_name": _company_name(t, c),
                        "unit_price": unit, "goods": unit * order.qty, "delivery": delivery,
                        "total": unit * order.qty + delivery, "eta": eta,
                        "feasible": eta <= self.feasibility * max(order.due - now, 0.0)})
        return out

    def upstream_quotes(self, sku: str, qty: float) -> list[dict]:
        return [q for q in (a.quote(sku, qty) for a in self.importers.values()) if q]

    def award_routes(self, hub: str, plans: list, vehicles) -> list:
        """Each planned route goes to the lowest bid among idle drivers whose vehicle type fits the plan."""
        t = self.t
        out = []
        free: dict[str, list] = defaultdict(list)
        for v in sorted(vehicles, key=lambda v: (v.rate, v.id)):
            free[v.vtype].append(v)
        # longest routes first, so the most valuable work goes to the cheapest bidder
        for veh, plan in sorted(plans, key=lambda p: _plan_key(p[1])):
            stops = [n for n, _ in plan]
            pool = free.get(veh.vtype, [])
            if not pool:
                out.append((veh, plan))
                continue
            bids = sorted(((self.drivers[v.id].bid(hub, stops), v) for v in pool), key=lambda b: (b[0], b[1].id))
            win_bid, win = bids[0]
            pool.remove(win)
            out.append((win, plan))
            self.remember("award", hub=hub, hub_name=_hub_name(t, hub), vehicle=win.id, driver=win.driver,
                          owner=win.owner, bid=round(win_bid), bids=len(bids),
                          next_bid=round(bids[1][0]) if len(bids) > 1 else None, stops=stops)
        return out

    # ---- disruption handling
    def _alternative(self, job: Job) -> str | None:
        t, now = self.t, self.t.env.now
        cands = [h for h in t.hubs if h != job.hub and t.hub_online(h) and t.hub_available(h, job.sku) >= job.qty]
        if not cands:
            return None
        return min(cands, key=lambda h: t.expected_minutes(h, job.dest, now, "motorcycle"))

    def rebalance(self, hub: str, reason: str) -> None:
        if not self.coordinate:
            return
        t = self.t
        for job in [j for j in t.pending[hub] if j.kind == "consumer"]:
            if reason == "stockout" and (t.hub_stock[hub][job.sku] >= job.qty or t.env.now - job.created < self.wait_threshold):
                continue
            alt = self._alternative(job)
            if alt:
                t.move_job(job, alt)
                self.remember("reallocate", order=job.order.id if job.order else None, from_hub=hub, to_hub=alt,
                              from_name=_hub_name(t, hub), to_name=_hub_name(t, alt), reason=reason)

    def on_node_status(self, node: str, online: bool, now: float) -> None:
        if node in self.t.hubs and not online:
            self.remember("hub_offline", hub=node, hub_name=_hub_name(self.t, node))
            self.rebalance(node, "hub offline")
        elif node in self.t.hubs and online:
            self.remember("hub_online", hub=node, hub_name=_hub_name(self.t, node))


class AgenticController:
    """Composition of the agentic layer exposed to the twin as a controller."""

    dispatch_interval_min = 30

    def __init__(self, use_forecast: bool = True, coordinate: bool = True, price: bool = True, name: str | None = None,
                 seed: int = 0, replen_max_route: float = 240, max_error_scale: float | None = 3.0):
        self.replen_max_route = replen_max_route
        self.max_error_scale = max_error_scale
        self.use_forecast = use_forecast
        self.coordinate = coordinate
        self.price = price
        self.seed = seed
        self.name = name or "A1"

    def attach(self, twin: Twin) -> None:
        self.t = twin
        self.orchestrator = Orchestrator(twin, coordinate=self.coordinate)
        self.inventory = InventoryAgent(twin, use_forecast=self.use_forecast, seed=self.seed,
                                        max_error_scale=self.max_error_scale)
        self.suppliers = {c: SupplierAgent(twin, c, self.orchestrator, price=self.price)
                          for c in twin.raw["market"]["suppliers"]}
        self.inventory.buyer = lambda h, s, q, pos, rate: self.suppliers[twin.company_of[h]].restock(h, s, q, pos, rate)
        self.consumer = ConsumerAgent(twin, self.orchestrator, coordinate=self.coordinate, price=self.price)
        self.fleet = FleetAgent(twin, self.orchestrator, urgency=self.inventory.minutes_to_stockout,
                                replen_max_route=self.replen_max_route, award=self.price)
        # Every agent is registered with the Orchestrator, which is the only way they reach each other.
        self.orchestrator.registry = {"consumer": self.consumer, "inventory": self.inventory, "fleet": self.fleet,
                                      **{f"supplier:{c}": a for c, a in self.suppliers.items()},
                                      **{f"importer:{u}": a for u, a in self.orchestrator.importers.items()},
                                      **{f"driver:{v}": a for v, a in self.orchestrator.drivers.items()}}

    def _reprice(self) -> None:
        inv = self.inventory if self.inventory.static is None else None
        for a in self.suppliers.values():
            a.reprice(inv)

    def review(self, day: int, hour: int) -> None:
        self.inventory.review(day, hour)
        self._reprice()

    def on_consumer_order(self, order: ConsumerOrder) -> None:
        self.consumer.on_order(order)

    def dispatch(self, hub: str, now: float) -> None:
        self.orchestrator.rebalance(hub, "stockout")
        self.fleet.dispatch(hub, now)
        if hub == self.t.hubs[-1]:
            self._reprice()

    def on_node_status(self, node: str, online: bool, now: float) -> None:
        self.orchestrator.on_node_status(node, online, now)


POLICIES = {
    "B0": "conventional platform (nearest hub, list prices, cheapest catalogue importer, first idle vehicle)",
    "A1": "agentic marketplace (all capabilities)",
    "A1-noPrice": "A1 without price optimisation (offers by delivery time only, fixed prices, default importer, no bidding)",
    "A1-noForecast": "A1 without forecasts (static reorder levels)",
    "A1-noCoord": "A1 without cross-hub coordination (nearest hub, no reallocation)",
    "A1-noSF": "A1 without store-and-forward messaging",
}


def make_controller(policy: str, seed: int = 0):
    """Factory for the experimental conditions."""
    from ..policies.baseline import BaselineController
    if policy == "B0":
        return BaselineController(), False
    if policy == "A1":
        return AgenticController(seed=seed), True
    if policy == "A1-noPrice":
        return AgenticController(price=False, name=policy, seed=seed), True
    if policy == "A1-noForecast":
        return AgenticController(use_forecast=False, name=policy, seed=seed), True
    if policy == "A1-noCoord":
        return AgenticController(coordinate=False, name=policy, seed=seed), True
    if policy == "A1-noSF":
        return AgenticController(name=policy, seed=seed), False
    if policy == "A1-unbounded":  # v1 error-scaling rule, for the real-demand check
        return AgenticController(name=policy, seed=seed, max_error_scale=None), True
    if policy == "A1-longRoutes":
        return AgenticController(name=policy, seed=seed, replen_max_route=480), True
    raise ValueError(policy)
