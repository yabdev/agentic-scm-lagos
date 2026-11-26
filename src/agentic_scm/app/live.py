"""Layer 8 support — the live system behind the API: the agentic marketplace twin advanced in steps.

In live mode the twin keeps generating background demand and orders from its scenario, while people in every role
(consumer, supplier company, importer or manufacturer, fleet owner, driver, administrator) watch and steer their
agents through the API, the USSD simulator and the mobile app. The clock advances on request (``advance``) or in a
background thread (``autoplay``). The role views below read the twin; they never change it except through the
platform actions (orders, cancellations, availability, hub status).
"""

from __future__ import annotations

import os
import threading
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from ..agents.agents import AgenticController
from ..config import load_config
from ..data.knowledge import OperationalStore
from ..physical.twin import MIN_PER_DAY, ConsumerOrder, Twin
from ..services.services import ServiceRegistry

COMPANY_COLOURS = {"C1": "#0f766e", "C2": "#2563eb", "C3": "#b45309"}
OWNER_COLOURS = {"F1": "#7c3aed", "F2": "#db2777", "IND": "#475569"}


def fmt_time(m: float | None) -> str | None:
    return None if m is None else f"day {int(m // MIN_PER_DAY)} {int(m % MIN_PER_DAY // 60):02d}:{int(m % 60):02d}"


class LiveSystem:
    def __init__(self, scenario: str = "normal", seed: int = 7, use_llm: bool | None = None,
                 db_path: str | Path = ":memory:", start_day: int = 3, start_hour: int = 9):
        if use_llm is None:
            use_llm = os.environ.get("AGENTIC_SCM_LLM", "1") == "1"
        self.lock = threading.RLock()
        self.controller = AgenticController(seed=seed)
        self.twin = Twin(load_config(), self.controller, scenario=scenario, seed=seed, store_and_forward=True)
        self.twin.start()
        self.services = ServiceRegistry(self.twin, self.controller, use_llm=use_llm)
        self.store = OperationalStore(db_path)
        self.twin.bus.subscribe("*", lambda ev, now: self.store.record_event(ev))
        self.twin.env.run(until=start_day * MIN_PER_DAY + start_hour * 60)
        self.user_orders: dict[str, list[str]] = defaultdict(list)
        self._auto: threading.Thread | None = None

    # ---------------------------------------------------------------- clock
    @property
    def now(self) -> float:
        return self.twin.env.now

    def clock(self) -> dict[str, Any]:
        t = self.now
        return {"minutes": round(t, 1), "day": int(t // MIN_PER_DAY), "time": f"{int(t % MIN_PER_DAY // 60):02d}:"
                f"{int(t % 60):02d}"}

    def advance(self, minutes: float) -> dict[str, Any]:
        with self.lock:
            end = min(self.now + minutes, self.twin.days * MIN_PER_DAY - 1)
            self.twin.env.run(until=end)
            return self.clock()

    def autoplay(self, sim_minutes_per_second: float = 5.0) -> None:
        def loop():
            while self.now < self.twin.days * MIN_PER_DAY - 2:
                time.sleep(1.0)
                self.advance(sim_minutes_per_second)
        if self._auto is None:
            self._auto = threading.Thread(target=loop, daemon=True)
            self._auto.start()

    # ------------------------------------------------------------- names
    def name(self, node: str) -> str:
        return self.twin.cfg.nodes[node].name

    def company_name(self, c: str) -> str:
        return self.twin.raw["market"]["suppliers"][c]["name"]

    def product_name(self, sku: str) -> str:
        return self.twin.cfg.product(sku)["name"]

    def owner_name(self, o: str) -> str:
        return self.twin.raw["market"]["fleet_owners"][o]

    def seller_name(self, u: str) -> str:
        return self.twin.raw["market"]["upstream"][u]["name"]

    def vehicle_for_driver(self, driver: str):
        return next((v for v in self.twin.vehicles if v.driver == driver), None)

    # --------------------------------------------------------------- orders
    def _new_order(self, zone: str, sku: str, qty: int, channel: str) -> ConsumerOrder:
        t = self.twin
        if zone not in t.retailers or sku not in t.skus or qty < 1:
            raise ValueError("unknown zone or product, or quantity below 1")
        now = self.now
        day = int(now // MIN_PER_DAY)
        promise = t.raw["demand"]["promise_hours"] * 60
        due = now + promise
        if due > day * MIN_PER_DAY + t.raw["time"]["dispatch_end_hour"] * 60:
            due = (day + 1) * MIN_PER_DAY + t.raw["time"]["dispatch_start_hour"] * 60 + promise
        return ConsumerOrder(t.next_id("O"), zone, sku, int(qty), now, due, channel)

    def offers(self, zone: str, sku: str, qty: int = 1) -> list[dict[str, Any]]:
        """The offers the Consumer Agent would see now, cheapest total first (nothing is reserved)."""
        with self.lock:
            o = self._new_order(zone, sku, qty, "preview")
            rows = self.controller.orchestrator.offers(o)
            for r in rows:
                r["eta"] = round(r["eta"])
            return sorted(rows, key=lambda r: (r["total"], r["eta"]))

    def place_order(self, zone: str, sku: str, qty: int, channel: str = "api", text: str | None = None,
                    user: str | None = None) -> ConsumerOrder:
        with self.lock:
            o = self._new_order(zone, sku, qty, channel)
            self.twin.orders[o.id] = o
            self.controller.on_consumer_order(o)
            self.store.upsert_order(o, text)
            if user:
                self.user_orders[user].insert(0, o.id)
            return o

    def order_status(self, order_id: str) -> dict[str, Any] | None:
        o = self.twin.orders.get(order_id)
        if o is None:
            return None
        eta = None
        if o.status in ("assigned", "dispatched") and o.hub:
            eta = round(self.services.cognitive.eta_minutes(o.hub, o.zone), 0)
        v = self.twin.vehicle_by_id.get(o.vehicle) if o.vehicle else None
        if v is None and o.status == "dispatched":
            v = next((x for x in self.twin.vehicles if x.busy and x.hub == o.hub and x.leg), None)
        why = next((d for d in reversed(self.twin.decision_log) if d.get("order") == o.id), None)
        return {"order_id": o.id, "status": o.status, "zone": o.zone, "zone_name": self.name(o.zone), "sku": o.sku,
                "product": self.product_name(o.sku), "qty": o.qty, "hub": o.hub,
                "hub_name": self.name(o.hub) if o.hub else None,
                "company": o.company, "company_name": self.company_name(o.company) if o.company else None,
                "unit_price": o.unit_price, "goods_ngn": round(o.unit_price * o.qty),
                "delivery_quote_ngn": o.quote_delivery, "delivery_paid_ngn": o.delivery_ngn or None,
                "due": fmt_time(o.due), "delivered": fmt_time(o.delivered),
                "on_time": (o.delivered is not None and o.delivered <= o.due), "travel_estimate_min": eta,
                "driver": v.driver if v else None, "vehicle": v.id if v else None,
                "agent_reason": why and self.services.xai.explain(why)}

    def cancel_order(self, order_id: str) -> dict[str, Any]:
        with self.lock:
            o = self.twin.orders.get(order_id)
            if o is None:
                return {"ok": False, "reason": "unknown order"}
            if o.status not in ("created", "assigned"):
                return {"ok": False, "reason": f"order already {o.status}; handled as a return by a human agent"}
            for h in self.twin.hubs:
                for j in list(self.twin.pending[h]):
                    if j.order is o:
                        self.twin.pending[h].remove(j)
            o.status = "cancelled"
            self.store.upsert_order(o)
            return {"ok": True, "order_id": o.id, "status": o.status}

    # ------------------------------------------------------------ disruption
    def set_node(self, node: str, online: bool, minutes: float | None = None) -> dict[str, Any]:
        with self.lock:
            t = self.twin
            t.bus.set_online(node, online, self.now)
            self.controller.on_node_status(node, online, self.now)
            if not online and minutes:
                def restore(env=t.env):
                    yield env.timeout(minutes)
                    t.bus.set_online(node, True, env.now)
                    self.controller.on_node_status(node, True, env.now)
                t.env.process(restore())
            return {"node": node, "online": t.bus.is_online(node)}

    def set_vehicle_online(self, vehicle_id: str, online: bool) -> dict[str, Any]:
        with self.lock:
            v = self.twin.vehicle_by_id.get(vehicle_id)
            if v is None:
                return {"ok": False, "reason": "unknown vehicle"}
            v.online = online
            self.twin.log_decision("driver", "availability", {"vehicle": v.id, "driver": v.driver, "online": online})
            return {"ok": True, "vehicle": v.id, "driver": v.driver, "online": online,
                    "note": "the current trip is finished first" if (v.busy and not online) else None}

    # -------------------------------------------------------------- the map
    def position(self, v) -> tuple[float, float, str]:
        nodes = self.twin.cfg.nodes
        if v.leg is None:
            n = nodes[v.hub]
            return n.lat, n.lon, "at hub"
        a, b, t0, t1 = v.leg
        f = 1.0 if t1 <= t0 else min(max((self.now - t0) / (t1 - t0), 0.0), 1.0)
        pa, pb = nodes[a], nodes[b]
        state = "unloading at " + pb.name if a == b else ("returning to " + pb.name if b == v.hub else "to " + pb.name)
        return pa.lat + (pb.lat - pa.lat) * f, pa.lon + (pb.lon - pa.lon) * f, state

    def map_state(self) -> dict[str, Any]:
        with self.lock:
            t = self.twin
            hubs = []
            for h in t.hubs:
                n, c = t.cfg.nodes[h], t.company_of[h]
                hubs.append({"id": h, "name": n.name, "lat": n.lat, "lon": n.lon, "company": c,
                             "company_name": self.company_name(c), "colour": COMPANY_COLOURS.get(c, "#333"),
                             "online": t.hub_online(h), "pending": len(t.pending[h]),
                             "prices": {s: t.price(h, s) for s in t.skus}})
            markets = [{"id": r, "name": t.cfg.nodes[r].name, "lat": t.cfg.nodes[r].lat, "lon": t.cfg.nodes[r].lon,
                        "online": t.bus.is_online(r)} for r in t.retailers]
            ups = []
            for u, d in t.raw["market"]["upstream"].items():
                site = t.cfg.upstream_sites.get(u)
                if site:
                    ups.append({"id": u, "name": d["name"], "kind": d["kind"], "site": d["site"],
                                "lat": site["lat"], "lon": site["lon"], "sells": list(d["sells"])})
            veh = []
            for v in t.vehicles:
                lat, lon, state = self.position(v)
                veh.append({"id": v.id, "driver": v.driver, "type": v.vtype, "owner": v.owner,
                            "owner_name": self.owner_name(v.owner), "colour": OWNER_COLOURS.get(v.owner, "#333"),
                            "lat": round(lat, 5), "lon": round(lon, 5), "busy": v.busy, "online": v.online,
                            "state": state if v.online or v.busy else "offline", "hub": v.hub})
            return {"clock": self.clock(), "hubs": hubs, "markets": markets, "upstream": ups, "vehicles": veh,
                    "companies": {c: {"name": self.company_name(c), "colour": COMPANY_COLOURS.get(c)}
                                  for c in t.raw["market"]["suppliers"]},
                    "owners": {o: {"name": n, "colour": OWNER_COLOURS.get(o)} for o, n in t.raw["market"]["fleet_owners"].items()}}

    # ------------------------------------------------------------ role views
    def _today(self, rows: list[dict]) -> list[dict]:
        day = int(self.now // MIN_PER_DAY)
        return [r for r in rows if int(r["t"] // MIN_PER_DAY) == day]

    def decisions_for(self, role: str, entity: str | None, limit: int = 12) -> list[dict[str, Any]]:
        t = self.twin
        def mine(d: dict) -> bool:
            if role in ("admin", "developer"):
                return True
            if role == "supplier":
                return d.get("company") == entity or (d.get("hub") in t.hubs and t.company_of.get(d.get("hub")) == entity
                                                       and d["action"] in ("assign_order", "dispatch", "reallocate",
                                                                           "hub_offline", "hub_online", "supplier_order"))
            if role == "importer":
                return d["action"] in ("buy_stock", "supplier_order") and d.get("seller") == entity
            if role == "fleet_owner":
                v = t.vehicle_by_id.get(d.get("vehicle", ""))
                return v is not None and v.owner == entity and d["action"] in ("award", "dispatch", "availability")
            if role == "driver":
                return d.get("driver") == entity and d["action"] in ("award", "dispatch", "availability")
            if role == "consumer":
                return d["action"] == "assign_order" and d.get("order") in set(self.user_orders.get(entity or "", []))
            return False
        rows = [d for d in reversed(t.decision_log) if mine(d)][:limit]
        return [{**d, "explanation": self.services.xai.explain(d), "when": fmt_time(d["t"])} for d in rows]

    def consumer_view(self, user: str, zone: str) -> dict[str, Any]:
        with self.lock:
            t = self.twin
            products = []
            for s in t.skus:
                offers = self.offers(zone, s, 1)
                best = offers[0] if offers else None
                products.append({"sku": s, "name": self.product_name(s), "offers": len(offers),
                                 "best": best and {k: best[k] for k in ("company_name", "hub_name", "unit_price",
                                                                         "delivery", "total", "eta", "feasible")},
                                 "range": [min(o["unit_price"] for o in offers), max(o["unit_price"] for o in offers)]
                                 if offers else None})
            orders = [self.order_status(o) for o in self.user_orders.get(user, [])[:8]]
            return {"clock": self.clock(), "zone": zone, "zone_name": self.name(zone), "products": products,
                    "orders": [o for o in orders if o], "decisions": self.decisions_for("consumer", user)}

    def supplier_view(self, company: str) -> dict[str, Any]:
        with self.lock:
            t = self.twin
            hubs = list(t.raw["market"]["suppliers"][company]["hubs"])
            inv = self.controller.inventory
            hub_rows = []
            for h in hubs:
                rows = []
                for s in t.skus:
                    rate = inv.hub_daily.get((h, s)) or t.hub_mean[h][s]
                    rows.append({"sku": s, "name": self.product_name(s), "stock": int(t.hub_stock[h][s]),
                                 "on_order": int(t.supplier_pipeline[h][s]), "cover_days": round(t.hub_stock[h][s] / max(rate, 1e-6), 1),
                                 "list_price": round(t.list_price(h, s), -1), "price": t.price(h, s),
                                 "multiplier": t.price_mult[h][s], "avg_cost": round(t.avg_cost[h][s])})
                hub_rows.append({"hub": h, "name": self.name(h), "online": t.hub_online(h), "pending": len(t.pending[h]),
                                 "products": rows})
            sales = [r for r in t.ledger if r["kind"] == "sale" and t.company_of.get(r["hub"]) == company]
            buys = [r for r in t.ledger if r["kind"] == "purchase" and r["company"] == company]
            td = self._today(sales)
            return {"clock": self.clock(), "company": company, "company_name": self.company_name(company),
                    "colour": COMPANY_COLOURS.get(company), "hubs": hub_rows,
                    "today": {"orders": len(td), "goods_ngn": round(sum(r["goods"] for r in td)),
                              "units": sum(r["qty"] for r in td)},
                    "total": {"orders": len(sales), "goods_ngn": round(sum(r["goods"] for r in sales)),
                              "purchases_ngn": round(sum(r["ngn"] for r in buys))},
                    "recent_sales": sales[-8:][::-1],
                    "recent_purchases": [{**r, "seller": self.seller_name(r["seller"]), "sku": self.product_name(r["sku"])}
                                         for r in buys[-6:][::-1]],
                    "decisions": self.decisions_for("supplier", company)}

    def importer_view(self, seller: str) -> dict[str, Any]:
        with self.lock:
            t = self.twin
            d = t.raw["market"]["upstream"][seller]
            rows = [r for r in t.ledger if r["kind"] == "purchase" and r["seller"] == seller]
            td = self._today(rows)
            by_company = defaultdict(float)
            for r in rows:
                by_company[self.company_name(r["company"])] += r["ngn"]
            outlook = {}
            inv = self.controller.inventory
            for s in d["sells"]:
                outlook[s] = {"name": self.product_name(s), "unit_price": round(t.base_price[s] * d["sells"][s]),
                              "network_daily_demand": round(sum(inv.hub_daily.get((h, s), t.hub_mean[h][s]) for h in t.hubs), 1),
                              "hub_stock": int(sum(t.hub_stock[h][s] for h in t.hubs)),
                              "on_order_all_sellers": int(sum(t.supplier_pipeline[h][s] for h in t.hubs))}
            return {"clock": self.clock(), "seller": seller, "name": d["name"], "kind": d["kind"], "site": d["site"],
                    "lead_time_days": d["lead_time_days"], "products": outlook,
                    "today": {"orders": len(td), "ngn": round(sum(r["ngn"] for r in td))},
                    "total": {"orders": len(rows), "ngn": round(sum(r["ngn"] for r in rows))},
                    "by_company": {k: round(v) for k, v in by_company.items()},
                    "recent": [{**r, "company": self.company_name(r["company"]), "sku": self.product_name(r["sku"])}
                               for r in rows[-8:][::-1]],
                    "decisions": self.decisions_for("importer", seller)}

    def _vehicle_row(self, v) -> dict[str, Any]:
        lat, lon, state = self.position(v)
        trips = [r for r in self.twin.ledger if r["kind"] == "trip" and r["vehicle"] == v.id]
        td = self._today(trips)
        return {"id": v.id, "driver": v.driver, "type": v.vtype, "hub": v.hub, "hub_name": self.name(v.hub),
                "owner": v.owner, "owner_name": self.owner_name(v.owner), "rate": v.rate, "busy": v.busy,
                "online": v.online, "state": state if (v.online or v.busy) else "offline",
                "lat": round(lat, 5), "lon": round(lon, 5), "trips": v.trips, "km": round(v.km, 1),
                "today": {"trips": len(td), "fees_ngn": round(sum(r["fees"] for r in td)),
                          "driver_ngn": round(sum(r["driver"] for r in td)),
                          "owner_ngn": round(sum(r["owner_share"] for r in td))},
                "total": {"fees_ngn": round(v.revenue), "driver_ngn": round(v.driver_margin), "owner_ngn": round(v.owner_margin)}}

    def fleet_view(self, owner: str) -> dict[str, Any]:
        with self.lock:
            t = self.twin
            rows = [self._vehicle_row(v) for v in t.vehicles if v.owner == owner]
            return {"clock": self.clock(), "owner": owner, "name": self.owner_name(owner), "vehicles": rows,
                    "today": {k: sum(r["today"][k] for r in rows) for k in ("trips", "fees_ngn", "driver_ngn", "owner_ngn")},
                    "total": {k: sum(r["total"][k] for r in rows) for k in ("fees_ngn", "driver_ngn", "owner_ngn")},
                    "busy": sum(r["busy"] for r in rows), "offline": sum(not r["online"] for r in rows),
                    "decisions": self.decisions_for("fleet_owner", owner)}

    def driver_view(self, driver: str) -> dict[str, Any]:
        with self.lock:
            t = self.twin
            v = self.vehicle_for_driver(driver)
            if v is None:
                return {"error": "unknown driver"}
            row = self._vehicle_row(v)
            trips = [r for r in t.ledger if r["kind"] == "trip" and r["vehicle"] == v.id][-10:][::-1]
            current = None
            if v.busy:
                cur_orders = [o for o in t.orders.values() if o.status == "dispatched" and o.hub == v.hub]
                current = {"state": row["state"], "leg": v.leg and {"from": self.name(v.leg[0]), "to": self.name(v.leg[1]),
                                                                    "arrive": fmt_time(v.leg[3])},
                           "orders_out_from_hub": len(cur_orders)}
            return {"clock": self.clock(), "vehicle": row, "current": current, "recent_trips": trips,
                    "share_rule": ("You keep all fees and pay fuel and upkeep." if v.owner == "IND" else
                                   f"You keep {int(t.raw['market']['driver_share'][v.vtype] * 100)}% of fees and buy fuel; "
                                   f"{self.owner_name(v.owner)} keeps the rest and pays upkeep."),
                    "decisions": self.decisions_for("driver", driver)}

    # ------------------------------------------------------------- dashboard
    def dashboard(self) -> dict[str, Any]:
        with self.lock:
            t = self.twin
            orders = list(t.orders.values())
            done = [o for o in orders if o.delivered is not None]
            due_past = [o for o in orders if o.due <= self.now]
            on_time = [o for o in due_past if o.delivered is not None and o.delivered <= o.due]
            veh = t.vehicles
            sales = [r for r in t.ledger if r["kind"] == "sale"]
            trips = [r for r in t.ledger if r["kind"] == "trip"]
            return {
                "clock": self.clock(), "scenario": t.scenario,
                "kpis": {"fill_rate": round(t.m["walkin_sold"] / t.m["walkin_demand"], 4) if t.m["walkin_demand"] else None,
                         "orders_total": len(orders), "orders_delivered": len(done),
                         "on_time_rate": round(len(on_time) / len(due_past), 4) if due_past else None,
                         "vehicle_km": round(sum(v.km for v in veh), 1),
                         "vehicles_busy": sum(v.busy for v in veh), "vehicles_total": len(veh),
                         "reallocations": int(t.m["reallocations"]),
                         "consumer_spend_ngn": round(sum(r["goods"] + r["delivery"] for r in sales)),
                         "driver_earnings_ngn": round(sum(r["driver"] for r in trips))},
                "hubs": {h: {"online": t.hub_online(h), "stock": dict(t.hub_stock[h]), "company": t.company_of[h],
                             "company_name": self.company_name(t.company_of[h]), "pending_jobs": len(t.pending[h])}
                         for h in t.hubs},
                "nodes": {n: {"name": t.cfg.nodes[n].name, "online": t.bus.is_online(n), "lat": t.cfg.nodes[n].lat,
                              "lon": t.cfg.nodes[n].lon, "kind": t.cfg.nodes[n].kind} for n in t.cfg.ids},
                "connection": self.services.connection.status()["bus"],
                "decisions": [{**d, "when": fmt_time(d["t"])} for d in self.services.xai.decisions(limit=14)],
                "llm": {"on": self.services.cognitive.llm_on},
            }
