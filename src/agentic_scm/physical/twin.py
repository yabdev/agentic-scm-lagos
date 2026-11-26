"""Layer 1 — Physical layer: a simulation-based twin of a scaled Lagos supply network.

The twin is a discrete-event simulation (SimPy, time unit = minutes). It represents a marketplace: supplier
companies that each own several distribution hubs, importers and manufacturers that restock them, retailers (market
clusters, which also serve as consumer delivery zones), vehicles of four types owned by fleet companies or by their
drivers, walk-in demand, remote consumer orders, and injected disruptions (grid-power outages at hubs, connectivity
loss at edge nodes, traffic disruption across the Lagos Lagoon, and a calendar-known demand surge). Every trade is
priced in naira: goods at each hub's price, deliveries at the hired vehicle's tariff, and restocking at the chosen
importer's price, so that consumer spending, supplier revenue and drivers' earnings can be measured.

Because there is no live coupling to a physical supply chain, this is a *digital model* in the sense of
Kritzinger et al. (2018). Sensors and actuators are simulated: retailers publish sales and stock counts, vehicles
publish delivery confirmations, hubs receive dispatch instructions, all through the Layer 2 event bus.

A controller (the non-agentic baseline or the agentic layer) makes all decisions through the hooks
``review``, ``on_consumer_order``, ``dispatch`` and ``on_node_status``. Random streams are separated by purpose
so that every policy faces identical demand, orders, and disruptions for a given seed (common random numbers).
"""

from __future__ import annotations

import functools
import itertools
import math
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np
import simpy

from ..config import REPO_ROOT, TwinConfig
from ..network.bus import Event, EventBus

MIN_PER_DAY = 1440.0

# Fictional drivers' names for the live screens (no effect on the simulation).
DRIVER_NAMES = ["Tunde Bakare", "Chinedu Okafor", "Musa Abdullahi", "Emeka Nwosu", "Sola Adeyemi", "Ibrahim Yusuf",
                "Kelechi Eze", "Femi Ogunleye", "Uche Obi", "Segun Alabi", "Aliyu Bello", "Ngozi Uzor", "Kunle Ajayi",
                "Bayo Olatunji", "Ifeanyi Okeke", "Yemi Adebayo", "Sani Garba", "Obinna Chukwu", "Dapo Oyelaran",
                "Hassan Lawal", "Chidi Nnamdi", "Wale Ogundipe", "Gbenga Afolabi", "Zainab Musa", "Tobi Adewale",
                "Nonso Ibe", "Rasheed Balogun", "Ada Okonkwo", "Victor Etim", "Joy Effiong"]


def _rng(seed: int, stream: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([seed, stream]))


@functools.lru_cache(maxsize=4)
def load_demand_trace(file: str, min_coverage: float, n_series: int) -> np.ndarray:
    """Real daily sales series for trace-driven runs, shape (n_series, trading days), each with mean 1.

    Source: UCI Online Retail II (Chen, 2012; CC BY 4.0), aggregated to daily quantity per stock code in
    data/processed/online_retail_daily.csv. Only trading days are kept (the retailer did not trade on Saturdays).
    The series are the n_series highest-volume products that sold on at least ``min_coverage`` of trading days,
    so that each represents a regularly stocked item; they are assigned to (retailer, product) pairs in a fixed
    shuffled order.
    """
    import pandas as pd
    d = pd.read_csv(REPO_ROOT / file, dtype={"StockCode": str})
    piv = d.pivot_table(index="date", columns="StockCode", values="Quantity", aggfunc="sum").sort_index().fillna(0.0)
    cov = (piv > 0).mean()
    eligible = cov[cov >= min_coverage].index
    top = piv[eligible].sum().sort_values(ascending=False).index[:n_series]
    if len(top) < n_series:
        raise ValueError(f"only {len(top)} series meet the coverage threshold; {n_series} needed")
    arr = piv[top].to_numpy(dtype=float).T
    arr = arr / arr.mean(axis=1, keepdims=True)
    return arr[np.random.default_rng(2026).permutation(n_series)]


@dataclass
class Vehicle:
    id: str
    vtype: str
    hub: str
    capacity: float
    busy: bool = False
    km: float = 0.0
    trips: int = 0
    busy_minutes: float = 0.0
    owner: str = "IND"          # fleet company id, or IND for an independent owner-driver
    driver: str = ""
    rate: float = 1.0           # the carrier's own factor on the posted tariff (its bid)
    online: bool = True         # a driver can go offline in the live system
    revenue: float = 0.0        # delivery fees earned (naira, whole run)
    driver_margin: float = 0.0  # what the driver keeps after fuel (and, if independent, upkeep)
    owner_margin: float = 0.0   # fleet company's share after upkeep
    jobs: int = 0
    km_all: float = 0.0         # all trip kilometres, including warm-up (for the wallet)
    leg: tuple | None = None    # (from, to, start, end) of the current movement, for the live map


@dataclass
class ConsumerOrder:
    id: str
    zone: str
    sku: str
    qty: int
    created: float
    due: float
    channel: str = "app"
    hub: str | None = None
    delivered: float | None = None
    status: str = "created"
    company: str | None = None
    unit_price: float = 0.0     # goods price locked when the order is accepted (naira per unit)
    quote_delivery: float = 0.0 # delivery quoted when the order is accepted
    delivery_ngn: float = 0.0   # delivery charge actually paid (the hired vehicle's tariff)
    vehicle: str | None = None


@dataclass
class Job:
    id: str
    kind: str  # "consumer" | "replen"
    hub: str
    dest: str
    sku: str
    qty: float
    created: float
    due: float | None = None
    order: ConsumerOrder | None = None
    fee: float = 0.0

    def load(self, cfg: TwinConfig, qty: float | None = None) -> float:
        return (self.qty if qty is None else qty) * cfg.product(self.sku)["volume"]


class Controller(Protocol):
    name: str
    dispatch_interval_min: int

    def attach(self, twin: "Twin") -> None: ...
    def review(self, day: int, hour: int) -> None: ...
    def on_consumer_order(self, order: ConsumerOrder) -> None: ...
    def dispatch(self, hub: str, now: float) -> None: ...
    def on_node_status(self, node: str, online: bool, now: float) -> None: ...


class Twin:
    def __init__(self, cfg: TwinConfig, controller: Controller, scenario: str = "normal", seed: int = 0,
                 store_and_forward: bool = True):
        self.cfg = cfg
        self.raw = cfg.raw
        self.scenario = scenario
        self.sc: dict[str, Any] = self.raw["scenarios"].get(scenario) or {}
        self.seed = seed
        self.env = simpy.Environment()
        self.bus = EventBus(store_and_forward=store_and_forward)
        self.controller = controller
        t = self.raw["time"]
        self.days = int(t["run_days"])
        self.warmup = int(t["warmup_days"])
        self.hist_days = int(t["history_days"])
        self.skus = cfg.skus
        self.retailers = cfg.retailers
        self.hubs = cfg.hubs
        self.home_hub = {r: cfg.nearest_hub(r) for r in self.retailers}
        self._ids = itertools.count(1)
        self._rng_travel = _rng(seed, 11)
        self._rng_lead = _rng(seed, 12)
        self._build_calendar()
        self._generate_demand()
        self._generate_orders()
        self._generate_outages()
        self._init_state()
        self.bus.subscribe("sale", self._on_sale)
        self.bus.subscribe("stock_count", self._on_stock_count)
        self.bus.subscribe("replen_delivered", self._on_replen_delivered)
        controller.attach(self)

    # ------------------------------------------------------------------ setup
    def _build_calendar(self) -> None:
        sc = self.raw["scenarios"]["surge"]
        self.hist_event = np.zeros(self.hist_days, dtype=bool)
        a, b = sc["history_event_days"]
        self.hist_event[a:b + 1] = True
        self.sim_event = np.zeros(self.days, dtype=bool)
        if self.scenario == "surge":
            a, b = self.sc["days"]
            self.sim_event[a:b + 1] = True
        self.surge_mult = float(sc["multiplier"])
        # Simulation day 0 is a Monday; history ends on the preceding Sunday.
        self.hist_dow = np.array([(d - self.hist_days) % 7 for d in range(self.hist_days)])
        self.sim_dow = np.array([d % 7 for d in range(self.days)])

    def mean_daily(self, r: str, s: str) -> float:
        return float(self.cfg.product(s)["base_daily"]) * self.cfg.nodes[r].weight

    def _draw_daily(self, rng: np.random.Generator, dow: np.ndarray, event: np.ndarray) -> np.ndarray:
        wk = np.array(self.raw["demand"]["weekday_factor"])
        k = float(self.raw["demand"]["dispersion"])
        out = np.zeros((len(self.retailers), len(self.skus), len(dow)))
        mult = wk[dow] * np.where(event, self.surge_mult, 1.0)
        for i, r in enumerate(self.retailers):
            for j, s in enumerate(self.skus):
                lam = self.mean_daily(r, s) * mult
                out[i, j] = rng.poisson(rng.gamma(k, lam / k))
        return out

    def _trace_daily(self) -> tuple[np.ndarray, np.ndarray]:
        """Walk-in demand taken from real retail records instead of the gamma-Poisson model.

        Each (retailer, product) pair is assigned one real daily sales series (UCI Online Retail II; see
        ``load_demand_trace``), rescaled so that its long-run mean equals the twin's mean for that pair. The seed
        chooses which window of consecutive trading days is used, so that replications see different real periods
        while all policies see the same one (common random numbers). The real day-to-day variation, spikes, and
        runs of zero sales are kept; the surge multiplier is applied on the same calendar-flagged days as in the
        generated model.
        """
        tr = self.raw["demand"]["trace"]
        series = load_demand_trace(tr["file"], float(tr.get("min_coverage", 0.7)),
                                   len(self.retailers) * len(self.skus))
        n_days = self.hist_days + self.days
        start = int(_rng(self.seed, 1).integers(0, series.shape[1] - n_days + 1))
        window = series[:, start:start + n_days]
        out = np.zeros((len(self.retailers), len(self.skus), n_days))
        for i, r in enumerate(self.retailers):
            for j, s in enumerate(self.skus):
                out[i, j] = window[i * len(self.skus) + j] * self.mean_daily(r, s)
        event = np.concatenate([self.hist_event, self.sim_event])
        out = np.round(out * np.where(event, self.surge_mult, 1.0))
        return out[:, :, :self.hist_days], out[:, :, self.hist_days:]

    def _generate_demand(self) -> None:
        if self.raw["demand"].get("trace"):
            self.hist_demand, self.sim_demand = self._trace_daily()
        else:
            self.hist_demand = self._draw_daily(_rng(self.seed, 1), self.hist_dow, self.hist_event)
            self.sim_demand = self._draw_daily(_rng(self.seed, 2), self.sim_dow, self.sim_event)
        t = self.raw["time"]
        self.open_h, self.close_h = int(t["open_hour"]), int(t["close_hour"])
        hours = self.close_h - self.open_h
        rng = _rng(self.seed, 3)
        # Split each day's demand uniformly across trading hours.
        self.hourly = np.zeros(self.sim_demand.shape + (hours,), dtype=np.int64)
        for idx in np.ndindex(self.sim_demand.shape):
            n = int(self.sim_demand[idx])
            if n:
                self.hourly[idx] = rng.multinomial(n, [1.0 / hours] * hours)

    def _generate_orders(self) -> None:
        d = self.raw["demand"]
        rng = _rng(self.seed, 4)
        weights = np.array([self.cfg.nodes[r].weight for r in self.retailers])
        weights = weights / weights.sum()
        sku_share = np.array([self.cfg.product(s)["base_daily"] for s in self.skus], dtype=float)
        sku_share /= sku_share.sum()
        h0, h1 = d["consumer_order_hours"]
        q0, q1 = d["consumer_qty"]
        wk = np.array(d["weekday_factor"])
        self.order_plan: list[tuple[float, str, str, int, str]] = []
        for day in range(self.days):
            lam = d["consumer_orders_per_day"] * wk[self.sim_dow[day]] * (self.surge_mult if self.sim_event[day] else 1.0)
            n = rng.poisson(lam)
            times = np.sort(rng.uniform(h0 * 60, h1 * 60, n)) + day * MIN_PER_DAY
            zones = rng.choice(len(self.retailers), n, p=weights)
            skus = rng.choice(len(self.skus), n, p=sku_share)
            qtys = rng.integers(q0, q1 + 1, n)
            chans = rng.choice(["app", "ussd", "whatsapp"], n, p=[0.45, 0.35, 0.20])
            for t, z, s, q, c in zip(times, zones, skus, qtys, chans):
                self.order_plan.append((float(t), self.retailers[z], self.skus[s], int(q), str(c)))
        # Historical consumer units per hub (for forecasting); same process without event days.
        self.hist_consumer_units = defaultdict(float)
        mean_q = (q0 + q1) / 2
        for i, r in enumerate(self.retailers):
            for j, s in enumerate(self.skus):
                self.hist_consumer_units[(self.home_hub[r], s)] += (
                    d["consumer_orders_per_day"] * weights[i] * sku_share[j] * mean_q)

    def _generate_outages(self) -> None:
        rng = _rng(self.seed, 5)
        self.outages: dict[str, list[tuple[float, float]]] = defaultdict(list)
        sc = self.sc
        if self.scenario == "power":
            a, b = sc["active_hours"]
            med, sig = sc["duration_hours"]["median"], sc["duration_hours"]["sigma"]
            for h in self.hubs:
                for day in range(self.days):
                    for _ in range(rng.poisson(sc["hub_outages_per_day"])):
                        start = day * MIN_PER_DAY + rng.uniform(a, b) * 60
                        dur = math.exp(math.log(med) + sig * rng.standard_normal()) * 60
                        self.outages[h].append((start, start + dur))
        elif self.scenario == "connectivity":
            a, b = sc["active_hours"]
            lo, hi = sc["duration_minutes"]
            for n in self.hubs + self.retailers:
                for day in range(self.days):
                    for _ in range(rng.poisson(sc["node_outages_per_day"])):
                        start = day * MIN_PER_DAY + rng.uniform(a, b) * 60
                        self.outages[n].append((start, start + rng.uniform(lo, hi)))
        for n, ivs in self.outages.items():  # merge overlaps
            ivs.sort()
            merged: list[tuple[float, float]] = []
            for s, e in ivs:
                if merged and s <= merged[-1][1]:
                    merged[-1] = (merged[-1][0], max(merged[-1][1], e))
                else:
                    merged.append((s, e))
            self.outages[n] = merged

    def _init_state(self) -> None:
        r_days = self.raw["retailers"]["initial_stock_days"]
        self.stock = {r: {s: round(self.mean_daily(r, s) * r_days) for s in self.skus} for r in self.retailers}
        self.view = {r: dict(v) for r, v in self.stock.items()}  # platform's view (updated by events)
        self.pipeline = {r: defaultdict(float) for r in self.retailers}
        self.hub_mean = {h: defaultdict(float) for h in self.hubs}
        for r in self.retailers:
            for s in self.skus:
                self.hub_mean[self.home_hub[r]][s] += self.mean_daily(r, s)
        for (h, s), u in self.hist_consumer_units.items():
            self.hub_mean[h][s] += u
        h_days = self.raw["hubs"]["initial_stock_days"]
        self.hub_stock = {h: {s: round(self.hub_mean[h][s] * h_days) for s in self.skus} for h in self.hubs}
        self.supplier_pipeline = {h: defaultdict(float) for h in self.hubs}
        self.pending: dict[str, list[Job]] = {h: [] for h in self.hubs}
        self.orders: dict[str, ConsumerOrder] = {}
        self.sales_history: dict[tuple[str, str], list[float]] = {
            (r, s): list(self.hist_demand[i, j]) for i, r in enumerate(self.retailers) for j, s in enumerate(self.skus)}
        self._today_sales = defaultdict(float)
        f = self.raw["fleet"]
        mk = self.raw["market"]
        self.vehicles: list[Vehicle] = []
        owners = [o for o in mk["fleet_owners"]]
        lo, hi = mk["carrier_rate_spread"]
        rate_rng = np.random.default_rng(2026)  # fixed across seeds: carriers keep their rates in every run
        for h in self.hubs:
            for vt, n in f["per_hub"][h].items():
                for k in range(n):
                    i = len(self.vehicles)
                    self.vehicles.append(Vehicle(f"{h}-{vt}-{k + 1}", vt, h, float(f["capacity_units"][vt]),
                                                 owner=owners[i % len(owners)], driver=DRIVER_NAMES[i % len(DRIVER_NAMES)],
                                                 rate=round(float(rate_rng.uniform(lo, hi)), 3)))
        self.vehicle_by_id = {v.id: v for v in self.vehicles}
        # Marketplace state: companies own hubs; prices are list price x a multiplier the Supplier Agent may adjust.
        self.company_of = {h: c for c, d in mk["suppliers"].items() for h in d["hubs"]}
        self.base_price = {s: float(mk["base_price_ngn"][s]) for s in self.skus}
        self.price_mult = {h: {s: 1.0 for s in self.skus} for h in self.hubs}
        self.sellers = {s: {u: float(d["sells"][s]) for u, d in mk["upstream"].items() if s in d["sells"]} for s in self.skus}
        self.default_seller = {s: min(self.sellers[s], key=lambda u: (self.sellers[s][u], u)) for s in self.skus}
        self.avg_cost = {h: {s: self.base_price[s] * self.sellers[s][self.default_seller[s]] for s in self.skus}
                         for h in self.hubs}
        self.cons_out = defaultdict(lambda: defaultdict(float))   # (hub, sku) -> {day: consumer units shipped}
        self.ledger: list[dict[str, Any]] = []                     # recent money movements, for the live screens
        self.rec_driver_margin = defaultdict(float)
        self.m: dict[str, Any] = defaultdict(float)
        self.daily: list[dict[str, float]] = []
        self.decision_log: list[dict[str, Any]] = []

    # ------------------------------------------------------------- utilities
    def now_day(self, t: float | None = None) -> int:
        return int((self.env.now if t is None else t) // MIN_PER_DAY)

    def hour(self, t: float | None = None) -> int:
        return int(((self.env.now if t is None else t) % MIN_PER_DAY) // 60)

    def recording(self, t: float | None = None) -> bool:
        return self.now_day(t) >= self.warmup

    def next_id(self, prefix: str) -> str:
        return f"{prefix}{next(self._ids)}"

    def event_flag(self, day: int) -> bool:
        if day < 0:
            return bool(self.hist_event[self.hist_days + day])
        return bool(self.sim_event[day]) if day < self.days else False

    def disruption_factor(self, a: str, b: str, t: float) -> float:
        if self.scenario != "traffic":
            return 1.0
        d0, d1 = self.sc["days"]
        if not (d0 <= self.now_day(t) <= d1):
            return 1.0
        if self.cfg.crosses_lagoon(a, b):
            return float(self.sc["island_crossing_multiplier"])
        return float(self.sc["citywide_multiplier"])

    def congestion(self, t: float, vtype: str) -> float:
        c = self.raw["network"]["congestion_by_hour"][self.hour(t)]
        sens = self.raw["fleet"]["congestion_sensitivity"][vtype]
        return 1.0 + (c - 1.0) * sens

    def expected_minutes(self, a: str, b: str, t: float, vtype: str) -> float:
        """Live estimate from the traffic feed (congestion profile and current disruption state)."""
        return self.cfg.free_flow(a, b) * self.congestion(t, vtype) * self.disruption_factor(a, b, t)

    def static_minutes(self, a: str, b: str) -> float:
        """Static planning estimate used by the baseline (free-flow time x 1.5 rule of thumb)."""
        return self.cfg.free_flow(a, b) * 1.5

    def actual_minutes(self, a: str, b: str, t: float, vtype: str) -> float:
        sig = self.raw["network"]["travel_noise_sigma"]
        return self.expected_minutes(a, b, t, vtype) * math.exp(sig * self._rng_travel.standard_normal() - sig * sig / 2)

    def hub_online(self, h: str) -> bool:
        return self.bus.is_online(h)

    def pending_qty(self, h: str, s: str, kind: str | None = None) -> float:
        return sum(j.qty for j in self.pending[h] if j.sku == s and (kind is None or j.kind == kind))

    def hub_available(self, h: str, s: str) -> float:
        return self.hub_stock[h][s] - self.pending_qty(h, s, "consumer")

    def idle_vehicles(self, h: str, role: str) -> list[Vehicle]:
        types = self.raw["fleet"]["roles"][role]
        return [v for v in self.vehicles if v.hub == h and not v.busy and v.online and v.vtype in types]

    # ------------------------------------------------------------ marketplace
    def list_price(self, h: str, s: str) -> float:
        c = self.company_of[h]
        return self.base_price[s] * (1.0 + float(self.raw["market"]["suppliers"][c]["markup"][s]))

    def price(self, h: str, s: str) -> float:
        """Current consumer price at a hub (list price x the Supplier Agent's multiplier), rounded to N10."""
        return round(self.list_price(h, s) * self.price_mult[h][s], -1)

    def avg_list_price(self, s: str) -> float:
        return float(np.mean([self.list_price(h, s) for h in self.hubs]))

    def tariff(self, vtype: str, km: float, rate: float = 1.0) -> float:
        t = self.raw["market"]["delivery_tariff"][vtype]
        return round((t["base"] + t["per_km"] * km) * rate, -1)

    def consumer_vtype(self, sku: str, qty: float) -> str:
        load = qty * self.cfg.product(sku)["volume"]
        return "motorcycle" if load <= self.raw["fleet"]["capacity_units"]["motorcycle"] else "tricycle"

    def delivery_quote(self, h: str, zone: str, sku: str, qty: float) -> float:
        """Lowest posted delivery price at the hub for this load (the cheapest carrier of the right type)."""
        vt = self.consumer_vtype(sku, qty)
        rates = [v.rate for v in self.vehicles if v.hub == h and v.vtype == vt] or [1.0]
        return self.tariff(vt, self.cfg.km(h, zone), min(rates))

    def lead_params(self, seller: str) -> dict[str, float]:
        return self.raw["market"]["upstream"][seller]["lead_time_days"]

    def record_money(self, kind: str, **row) -> None:
        self.ledger.append({"t": round(self.env.now, 1), "kind": kind, **row})
        if len(self.ledger) > 4000:
            del self.ledger[:1000]

    def log_decision(self, agent: str, action: str, reason: dict[str, Any]) -> None:
        if len(self.decision_log) < 20000:
            self.decision_log.append({"t": round(self.env.now, 1), "agent": agent, "action": action, **reason})

    # ------------------------------------------------------- platform handlers
    def _on_sale(self, ev: Event, now: float) -> None:
        r = ev.source
        for s, q in ev.payload["sold"].items():
            self.view[r][s] -= q
            self._today_sales[(r, s)] += q

    def _on_stock_count(self, ev: Event, now: float) -> None:
        self.view[ev.source] = dict(ev.payload["stock"])

    def _on_replen_delivered(self, ev: Event, now: float) -> None:
        p = ev.payload
        self.view[p["retailer"]][p["sku"]] += p["qty"]

    # ---------------------------------------------------------- actions (API)
    def create_replen(self, hub: str, retailer: str, sku: str, qty: float, reason: str = "") -> Job:
        job = Job(self.next_id("J"), "replen", hub, retailer, sku, float(qty), self.env.now)
        self.pending[hub].append(job)
        self.pipeline[retailer][sku] += qty
        self.m["replen_jobs"] += 1
        return job

    def create_consumer_job(self, hub: str, order: ConsumerOrder) -> Job:
        order.hub = hub
        order.status = "assigned"
        if order.company is None:           # price is locked at acceptance; the conventional platform charges list price
            order.company = self.company_of[hub]
            order.unit_price = self.price(hub, order.sku)
            order.quote_delivery = self.delivery_quote(hub, order.zone, order.sku, order.qty)
        job = Job(self.next_id("J"), "consumer", hub, order.zone, order.sku, float(order.qty), self.env.now,
                  due=order.due, order=order)
        self.pending[hub].append(job)
        return job

    def move_job(self, job: Job, new_hub: str) -> None:
        self.pending[job.hub].remove(job)
        job.hub = new_hub
        if job.order:
            job.order.hub = new_hub
        self.pending[new_hub].append(job)
        self.m["reallocations"] += 1

    def place_supplier_order(self, hub: str, sku: str, qty: float, seller: str | None = None) -> None:
        seller = seller or self.default_seller[sku]
        lt = self.lead_params(seller)
        days = max(lt["min"], self._rng_lead.normal(lt["mean"], lt["sd"]))
        unit = self.base_price[sku] * self.sellers[sku][seller]
        self.supplier_pipeline[hub][sku] += qty
        self.m["supplier_orders"] += 1
        if self.recording():
            self.m["purchase_ngn"] += unit * qty
            self.m["purchase_base_ngn"] += self.base_price[sku] * qty
            self.m["purchase_from_" + seller] += unit * qty
        self.record_money("purchase", hub=hub, company=self.company_of[hub], seller=seller, sku=sku, qty=qty,
                          ngn=round(unit * qty), lead_days=round(days, 2))
        self.env.process(self._supplier_delivery(hub, sku, qty, days * MIN_PER_DAY, unit))

    def start_trip(self, vehicle: Vehicle, stops: list[tuple[str, list[Job]]]) -> bool:
        """Load jobs at the hub and start a multi-stop trip. Returns False if nothing could be loaded."""
        h = vehicle.hub
        if not self.hub_online(h):
            return False
        loaded: list[tuple[str, list[tuple[Job, float]]]] = []
        cap_left = vehicle.capacity
        for node, jobs in stops:
            group = []
            for job in jobs:
                if job not in self.pending[h]:
                    continue
                vol = self.cfg.product(job.sku)["volume"]
                if job.kind == "consumer":
                    if self.hub_stock[h][job.sku] < job.qty or job.load(self.cfg) > cap_left + 1e-9:
                        continue
                    q = job.qty
                else:
                    q = min(job.qty, self.hub_stock[h][job.sku], math.floor(cap_left / vol))
                    if q <= 0:
                        continue
                self.hub_stock[h][job.sku] -= q
                if job.kind == "consumer":
                    self.cons_out[(h, job.sku)][self.now_day()] += q
                cap_left -= q * vol
                job.qty -= q
                if job.qty <= 1e-9:
                    self.pending[h].remove(job)
                group.append((job, q))
                if job.order:
                    job.order.status = "dispatched"
            if group:
                loaded.append((node, group))
        if not loaded:
            return False
        vehicle.busy = True
        vehicle.trips += 1
        self.m["trips"] += 1
        self.env.process(self._trip(vehicle, loaded))
        return True

    # -------------------------------------------------------------- processes
    def _supplier_delivery(self, hub: str, sku: str, qty: float, delay: float, unit: float):
        yield self.env.timeout(delay)
        old = max(self.hub_stock[hub][sku], 0)
        self.avg_cost[hub][sku] = (old * self.avg_cost[hub][sku] + qty * unit) / max(old + qty, 1e-9)
        self.hub_stock[hub][sku] += qty
        self.supplier_pipeline[hub][sku] -= qty

    def _trip(self, v: Vehicle, loaded: list[tuple[str, list[tuple[Job, float]]]]):
        start = self.env.now
        cur = v.hub
        svc = self.raw["network"]["service_time_min"][v.vtype]
        mk = self.raw["market"]
        trip_km, fees = 0.0, 0.0
        for node, group in loaded:
            dt = self.actual_minutes(cur, node, self.env.now, v.vtype)
            v.leg = (cur, node, self.env.now, self.env.now + dt)
            yield self.env.timeout(dt)
            self._add_km(v, cur, node)
            trip_km += self.cfg.km(cur, node)
            v.leg = (node, node, self.env.now, self.env.now + svc)
            yield self.env.timeout(svc)
            rec = self.recording()
            stop_fee = 0.0
            for job, q in group:
                if job.kind == "replen":
                    self.stock[node][job.sku] += q
                    self.pipeline[node][job.sku] -= q
                    self.bus.publish(Event("replen_delivered", v.id, self.env.now,
                                           {"retailer": node, "sku": job.sku, "qty": q}), self.env.now)
                    trade = self.list_price(v.hub, job.sku) * (1.0 - mk["trade_discount"]) * q
                    if rec:
                        self.m["replen_units"] += q
                        self.m["b2b_revenue_ngn"] += trade
                        self.m["revenue_" + self.company_of[v.hub]] += trade
                        self.m["cogs_ngn"] += self.avg_cost[v.hub][job.sku] * q
                else:
                    o = job.order
                    o.delivered = self.env.now
                    o.status = "delivered"
                    o.vehicle = v.id
                    o.delivery_ngn = self.tariff(v.vtype, self.cfg.km(v.hub, node), v.rate)
                    fees += o.delivery_ngn
                    goods = o.unit_price * o.qty
                    self.record_money("sale", order=o.id, company=o.company, hub=v.hub, sku=o.sku, qty=o.qty,
                                      goods=round(goods), delivery=o.delivery_ngn, vehicle=v.id)
                    if self.recording(o.created):
                        self.m["consumer_goods_ngn"] += goods
                        self.m["consumer_delivery_ngn"] += o.delivery_ngn
                        self.m["revenue_" + self.company_of[v.hub]] += goods
                        self.m["cogs_ngn"] += self.avg_cost[v.hub][o.sku] * o.qty
            if any(job.kind == "replen" for job, _ in group):
                stop_fee = self.tariff(v.vtype, self.cfg.km(v.hub, node), v.rate)   # one B2B delivery charge per stop
                fees += stop_fee
            cur = node
        dt = self.actual_minutes(cur, v.hub, self.env.now, v.vtype)
        v.leg = (cur, v.hub, self.env.now, self.env.now + dt)
        yield self.env.timeout(dt)
        self._add_km(v, cur, v.hub)
        trip_km += self.cfg.km(cur, v.hub)
        v.leg = None
        v.busy = False
        v.busy_minutes += self.env.now - start
        self._settle_trip(v, trip_km, fees)

    def _settle_trip(self, v: Vehicle, km: float, fees: float) -> None:
        """Split a trip's fees: fleet drivers keep a share and buy fuel; owners keep the rest and pay upkeep."""
        mk = self.raw["market"]
        fuel = km * mk["fuel_l_per_km"][v.vtype] * mk["fuel_price_ngn_per_l"]
        upkeep = max(km * self.raw["fleet"]["cost_per_km_ngn"][v.vtype] - fuel, 0.0)
        if v.owner == "IND":
            driver, owner = fees - fuel - upkeep, 0.0
        else:
            share = mk["driver_share"][v.vtype]
            driver, owner = share * fees - fuel, (1 - share) * fees - upkeep
        v.revenue += fees
        v.km_all += km
        v.driver_margin += driver
        v.owner_margin += owner
        v.jobs += 1
        self.record_money("trip", vehicle=v.id, owner=v.owner, km=round(km, 1), fees=round(fees),
                          driver=round(driver), owner_share=round(owner))
        if self.recording():
            self.m["fees_ngn"] += fees
            self.m["driver_margin_ngn"] += driver
            self.m["owner_margin_ngn"] += owner
            self.rec_driver_margin[v.id] += driver

    def _add_km(self, v: Vehicle, a: str, b: str) -> None:
        if self.recording():
            km = self.cfg.km(a, b)
            v.km += km
            self.m["km_" + v.vtype] += km

    def _sales_process(self):
        n_hours = self.close_h - self.open_h
        for day in range(self.days):
            for k in range(n_hours):
                t = day * MIN_PER_DAY + (self.open_h + k + 0.5) * 60
                if t > self.env.now:
                    yield self.env.timeout(t - self.env.now)
                rec = self.recording()
                for i, r in enumerate(self.retailers):
                    sold = {}
                    for j, s in enumerate(self.skus):
                        dem = int(self.hourly[i, j, day, k])
                        if not dem:
                            continue
                        sale = min(dem, max(self.stock[r][s], 0))
                        self.stock[r][s] -= sale
                        if sale:
                            sold[s] = sale
                        if rec:
                            self.m["walkin_demand"] += dem
                            self.m["walkin_sold"] += sale
                            if sale < dem:
                                self.m["stockout_hours"] += 1
                                self.m["lost_units"] += dem - sale
                                self.lost_by_node_day[r][day] += dem - sale
                    if sold:
                        self.bus.publish(Event("sale", r, self.env.now, {"sold": sold}), self.env.now)

    def _order_process(self):
        d = self.raw["demand"]
        promise = d["promise_hours"] * 60
        end_h = self.raw["time"]["dispatch_end_hour"]
        for t, zone, sku, qty, chan in self.order_plan:
            if t > self.env.now:
                yield self.env.timeout(t - self.env.now)
            day = self.now_day()
            due = t + promise
            if due > day * MIN_PER_DAY + end_h * 60:
                due = (day + 1) * MIN_PER_DAY + (self.raw["time"]["dispatch_start_hour"] * 60) + promise
            o = ConsumerOrder(self.next_id("O"), zone, sku, qty, t, due, chan)
            self.orders[o.id] = o
            self.controller.on_consumer_order(o)

    def _review_process(self):
        for day in range(self.days):
            for hour in (self.raw["hubs"]["review_hour"], 13):
                t = day * MIN_PER_DAY + hour * 60
                if t > self.env.now:
                    yield self.env.timeout(t - self.env.now)
                self.controller.review(day, hour)

    def _dispatch_process(self):
        t0, t1 = self.raw["time"]["dispatch_start_hour"], self.raw["time"]["dispatch_end_hour"]
        step = self.controller.dispatch_interval_min
        for day in range(self.days):
            t = day * MIN_PER_DAY + t0 * 60
            while t < day * MIN_PER_DAY + t1 * 60:
                if t > self.env.now:
                    yield self.env.timeout(t - self.env.now)
                for h in self.hubs:
                    if self.hub_online(h) and self.pending[h]:
                        self.controller.dispatch(h, self.env.now)
                t += step

    def _outage_process(self, node: str):
        for start, end in self.outages[node]:
            if start > self.env.now:
                yield self.env.timeout(start - self.env.now)
            self.bus.set_online(node, False, self.env.now)
            if self.recording():
                self.m["offline_minutes"] += end - start
            self.controller.on_node_status(node, False, self.env.now)
            yield self.env.timeout(end - self.env.now)
            self.bus.set_online(node, True, self.env.now)
            self.controller.on_node_status(node, True, self.env.now)

    def _end_of_day_process(self):
        count_t = self.raw["time"]["stock_count_hour"] * 60
        for day in range(self.days):
            t = day * MIN_PER_DAY + count_t
            if t > self.env.now:
                yield self.env.timeout(t - self.env.now)
            for r in self.retailers:
                self.bus.publish(Event("stock_count", r, self.env.now, {"stock": dict(self.stock[r])}), self.env.now)
            t = (day + 1) * MIN_PER_DAY - 1
            yield self.env.timeout(t - self.env.now)
            for (r, s), hist in self.sales_history.items():
                hist.append(self._today_sales.pop((r, s), 0.0))
            self._snapshot(day)

    def _snapshot(self, day: int) -> None:
        held = sum(sum(v.values()) for v in self.stock.values()) + sum(sum(v.values()) for v in self.hub_stock.values())
        snap = {"day": day, "walkin_demand": self.m["walkin_demand"], "walkin_sold": self.m["walkin_sold"],
                "lost_units": self.m["lost_units"], "held_units": held}
        due_today = [o for o in self.orders.values() if self.now_day(o.due) == day]
        snap["orders_due"] = len(due_today)
        snap["orders_on_time"] = sum(1 for o in due_today if o.delivered is not None and o.delivered <= o.due)
        self.daily.append(snap)
        if self.recording():
            self.m["holding_units_days"] += held

    # ------------------------------------------------------------------- run
    @property
    def lost_by_node_day(self) -> dict[str, list[int]]:
        """Recorded lost walk-in units per retailer and day (bookkeeping only; no random draws)."""
        if not hasattr(self, "_lost_by_node_day"):
            self._lost_by_node_day = {r: [0] * self.days for r in self.retailers}
        return self._lost_by_node_day

    def start(self) -> None:
        """Register the twin's processes (used by ``run`` and by the live service, which advances in steps)."""
        if getattr(self, "_started", False):
            return
        self._started = True
        self.env.process(self._sales_process())
        self.env.process(self._order_process())
        self.env.process(self._review_process())
        self.env.process(self._dispatch_process())
        self.env.process(self._end_of_day_process())
        for n in self.outages:
            self.env.process(self._outage_process(n))

    def run(self) -> dict[str, Any]:
        self.start()
        self.env.run(until=self.days * MIN_PER_DAY)
        return self.metrics()

    def metrics(self) -> dict[str, Any]:
        m = self.m
        rec = [o for o in self.orders.values() if self.recording(o.created)]
        horizon = self.days * MIN_PER_DAY
        cycle = np.array([((o.delivered if o.delivered is not None else horizon) - o.created) / 60 for o in rec])
        on_time = np.array([o.delivered is not None and o.delivered <= o.due for o in rec])
        km = {k[3:]: v for k, v in m.items() if k.startswith("km_")}
        costs = self.raw["fleet"]["cost_per_km_ngn"]
        c = self.raw["costs"]
        transport = sum(km.get(vt, 0.0) * costs[vt] for vt in costs)
        late = int((~on_time).sum()) if len(on_time) else 0
        cost = (transport + m["holding_units_days"] * c["holding_ngn_per_unit_day"]
                + m["lost_units"] * c["lost_sale_ngn_per_unit"] + late * c["late_order_ngn"])
        rec_days = self.days - self.warmup
        done = [o for o in rec if o.delivered is not None]
        goods = sum(o.unit_price * o.qty for o in done)
        ref = sum(self.avg_list_price(o.sku) * o.qty for o in done)
        margins = np.array([self.rec_driver_margin.get(v.id, 0.0) / rec_days for v in self.vehicles])
        companies = list(self.raw["market"]["suppliers"])
        return {
            "policy": self.controller.name, "scenario": self.scenario, "seed": self.seed,
            "fill_rate": m["walkin_sold"] / m["walkin_demand"] if m["walkin_demand"] else 1.0,
            "lost_units": m["lost_units"], "stockout_hours": m["stockout_hours"],
            "orders": len(rec), "on_time_rate": float(on_time.mean()) if len(on_time) else 1.0,
            "cycle_mean_h": float(cycle.mean()) if len(cycle) else 0.0,
            "cycle_p95_h": float(np.percentile(cycle, 95)) if len(cycle) else 0.0,
            "undelivered": int(sum(1 for o in rec if o.delivered is None)),
            "vehicle_km": float(sum(km.values())), "km_by_type": km,
            "trips": m["trips"], "reallocations": m["reallocations"],
            "router_calls": int(m["router_calls"]), "router_cap_reached": int(m["router_cap_reached"]),
            "transport_cost_ngn": transport, "total_cost_ngn": cost,
            "cost_per_day_ngn": cost / rec_days,
            "events_published": self.bus.stats["published"], "events_dropped": self.bus.stats["dropped"],
            "events_queued": self.bus.stats["queued"], "events_replayed": self.bus.stats["replayed"],
            "sync_delay_max_min": max(self.bus.sync_delays) if self.bus.sync_delays else 0.0,
            "offline_minutes": m["offline_minutes"],
            "consumer_paid_mean_ngn": float(np.mean([o.unit_price * o.qty + o.delivery_ngn for o in done])) if done else 0.0,
            "goods_price_index": goods / ref if ref else 1.0,
            "delivery_mean_ngn": float(np.mean([o.delivery_ngn for o in done])) if done else 0.0,
            "consumer_goods_ngn": m["consumer_goods_ngn"], "consumer_delivery_ngn": m["consumer_delivery_ngn"],
            "b2b_revenue_ngn": m["b2b_revenue_ngn"],
            "supplier_revenue_ngn": m["consumer_goods_ngn"] + m["b2b_revenue_ngn"],
            "supplier_gross_margin_ngn": m["consumer_goods_ngn"] + m["b2b_revenue_ngn"] - m["cogs_ngn"],
            "revenue_by_company": {c: m["revenue_" + c] for c in companies},
            "purchase_ngn": m["purchase_ngn"],
            "purchase_price_index": m["purchase_ngn"] / m["purchase_base_ngn"] if m["purchase_base_ngn"] else 1.0,
            "purchase_by_seller": {u: m["purchase_from_" + u] for u in self.raw["market"]["upstream"]},
            "fees_ngn": m["fees_ngn"], "driver_margin_ngn": m["driver_margin_ngn"], "owner_margin_ngn": m["owner_margin_ngn"],
            "driver_margin_per_day_mean": float(margins.mean()), "driver_margin_per_day_min": float(margins.min()),
            "driver_margin_per_day_max": float(margins.max()),
            "driver_margin_per_km": m["driver_margin_ngn"] / max(sum(km.values()), 1e-9),
            "daily": self.daily,
            "lost_by_node_day": {r: list(v) for r, v in self.lost_by_node_day.items()},
        }
