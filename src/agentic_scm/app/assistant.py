"""Layer 7/8 — "Ask your agent": a conversational assistant on every role's screen.

Each person talks to the agent that acts for them (the Consumer Agent for a consumer, the company's Supplier Agent
for a supplier, and so on). The frontier model (Anthropic Claude) understands the question in English or Nigerian
Pidgin and decides which platform tools to call; the tools read the live twin, limited to what that role may see,
and may take only the actions that role may take (a consumer can order or cancel, a driver can go online or
offline). The answer is written from the tool results, so every figure comes from the platform, not the model.

Without a model key or network, a keyword fallback answers the most common questions from the same tools
(Resilient AI), so every screen still responds.
"""

from __future__ import annotations

import json
import re
import time
from typing import Any, Callable

from ..models import llm
from ..models.language import RuleParser

ROLE_INTRO = {
    "consumer": "You are the Consumer Agent of a Lagos supply-chain marketplace, acting for one shopper. You compare "
                "offers from the supplier companies, buy the cheapest one that can arrive on time, and track orders.",
    "supplier": "You are the Supplier Agent of a supplier (distribution) company in a Lagos marketplace. You set the "
                "company's prices at each of its hubs from stock levels and restock from importers and manufacturers.",
    "importer": "You are the agent of an importer or manufacturer that sells in bulk to supplier companies in a Lagos "
                "marketplace. You quote prices and lead times and watch demand.",
    "fleet_owner": "You are the agent of a fleet company in a Lagos marketplace. Your vehicles' Driver Agents bid for "
                   "delivery routes; the lowest bid wins. You watch vehicles, earnings and availability.",
    "driver": "You are the Driver Agent of one delivery driver in a Lagos marketplace. You bid for routes at the "
              "driver's rate, and keep track of the driver's trips and earnings (margin after fuel).",
    "admin": "You are the operations agent of a Lagos supply-chain marketplace platform, with a view of everything.",
    "developer": "You are the operations agent of a Lagos supply-chain marketplace platform, with a view of everything.",
}

STYLE = ("Answer briefly (at most about 90 words), in the same language and register as the user: if they write "
         "Nigerian Pidgin, answer in Nigerian Pidgin. Use only figures returned by the tools; never invent numbers, "
         "names or orders. Money is in naira, written like N12,500. Times are simulation times (day and clock). If a "
         "tool shows a decision's reason, explain it plainly. If something cannot be done in this role, say so. "
         "Before placing an order, make sure the product, quantity and area are known (the shopper's home area is "
         "the default).")


def _ngn(x: float) -> str:
    return f"N{x:,.0f}"


class Toolbox:
    """Platform tools exposed to the assistant, checked against the caller's role and entity."""

    def __init__(self, live, user: dict[str, Any]):
        self.lv, self.user = live, user
        self.role, self.entity, self.sub = user.get("role"), user.get("entity"), user.get("sub")

    # ---- specs (Anthropic tool format)
    def specs(self) -> list[dict[str, Any]]:
        skus = list(self.lv.twin.skus)
        zones = list(self.lv.twin.retailers)
        S = {"type": "string", "enum": skus, "description": "product code"}
        Z = {"type": "string", "enum": zones, "description": "delivery area (market zone) id, e.g. R06 = Yaba"}
        all_tools = {
            "catalogue": ({"description": "List products (codes and names) and delivery areas (ids and names).",
                           "input_schema": {"type": "object", "properties": {}}}, "all"),
            "compare_offers": ({"description": "Current offers for a product delivered to an area: each supplier "
                                               "company hub's unit price, delivery price, total and delivery estimate.",
                                "input_schema": {"type": "object", "properties": {"sku": S, "zone": Z,
                                                 "qty": {"type": "integer", "minimum": 1, "maximum": 50}},
                                                 "required": ["sku"]}}, {"consumer", "supplier", "admin", "developer"}),
            "place_order": ({"description": "Place an order; the Consumer Agent buys the cheapest offer that can "
                                            "arrive on time. Returns the order, price and reason.",
                             "input_schema": {"type": "object", "properties": {"sku": S, "qty": {"type": "integer",
                                              "minimum": 1, "maximum": 50}, "zone": Z}, "required": ["sku", "qty"]}},
                            {"consumer", "admin", "developer"}),
            "my_orders": ({"description": "The shopper's recent orders with status, price paid, driver and reason.",
                           "input_schema": {"type": "object", "properties": {}}}, {"consumer"}),
            "track_order": ({"description": "Status of one order (id like O123).",
                             "input_schema": {"type": "object", "properties": {"order_id": {"type": "string"}},
                                              "required": ["order_id"]}}, {"consumer", "admin", "developer"}),
            "cancel_order": ({"description": "Cancel an order that has not left the hub.",
                              "input_schema": {"type": "object", "properties": {"order_id": {"type": "string"}},
                                               "required": ["order_id"]}}, {"consumer", "admin", "developer"}),
            "company_overview": ({"description": "The supplier company's hubs: stock, days of cover, list and current "
                                                 "prices, sales today and in total, recent restocking purchases.",
                                  "input_schema": {"type": "object", "properties": {}}}, {"supplier"}),
            "demand_forecast": ({"description": "Forecast daily demand for a product at one market zone's shops, with "
                                                "the main reasons (from the forecasting model).",
                                 "input_schema": {"type": "object", "properties": {"zone": Z, "sku": S},
                                                  "required": ["zone", "sku"]}},
                                {"supplier", "importer", "admin", "developer"}),
            "importer_overview": ({"description": "The importer's or manufacturer's prices, lead time, orders received "
                                                  "today and in total by company, and network demand and stock.",
                                   "input_schema": {"type": "object", "properties": {}}}, {"importer"}),
            "fleet_overview": ({"description": "The fleet company's vehicles: driver, state, location, trips and "
                                               "earnings today and in total (fees, driver share, owner share).",
                                "input_schema": {"type": "object", "properties": {}}}, {"fleet_owner"}),
            "set_vehicle_availability": ({"description": "Take one of the fleet's vehicles off or on duty.",
                                          "input_schema": {"type": "object", "properties": {
                                              "vehicle": {"type": "string"}, "online": {"type": "boolean"}},
                                              "required": ["vehicle", "online"]}}, {"fleet_owner"}),
            "driver_overview": ({"description": "This driver's vehicle, current trip, location, today's and total "
                                                "fees and margin, and recent trips.",
                                 "input_schema": {"type": "object", "properties": {}}}, {"driver"}),
            "set_my_availability": ({"description": "Go online (accept routes) or offline.",
                                     "input_schema": {"type": "object", "properties": {"online": {"type": "boolean"}},
                                                      "required": ["online"]}}, {"driver"}),
            "recent_decisions": ({"description": "The latest decisions the agents made for this user, each with its "
                                                 "plain-English reason.",
                                  "input_schema": {"type": "object", "properties": {
                                      "limit": {"type": "integer", "minimum": 1, "maximum": 15}}}}, "all"),
            "platform_overview": ({"description": "Whole-platform indicators: on-time rate, orders, vehicle-km, hubs "
                                                  "online, consumer spending and driver earnings.",
                                   "input_schema": {"type": "object", "properties": {}}}, {"admin", "developer"}),
        }
        out = []
        for name, (spec, roles) in all_tools.items():
            if roles == "all" or self.role in roles:
                out.append({"name": name, **spec})
        return out

    def allowed(self) -> set[str]:
        return {t["name"] for t in self.specs()}

    # ---- execution
    def call(self, name: str, args: dict[str, Any]) -> Any:
        if name not in self.allowed():
            return {"error": f"the {self.role} role cannot use {name}"}
        lv = self.lv
        try:
            if name == "catalogue":
                return {"products": {s: lv.product_name(s) for s in lv.twin.skus},
                        "areas": {r: lv.name(r) for r in lv.twin.retailers}}
            if name == "compare_offers":
                zone = args.get("zone") or self.entity if self.role == "consumer" else args.get("zone") or "R06"
                rows = lv.offers(zone, args["sku"], int(args.get("qty") or 1))
                return {"area": lv.name(zone), "product": lv.product_name(args["sku"]), "qty": int(args.get("qty") or 1),
                        "offers": [{k: r[k] for k in ("company_name", "hub_name", "unit_price", "delivery", "total",
                                                       "eta", "feasible")} for r in rows]}
            if name == "place_order":
                zone = args.get("zone") or (self.entity if self.role == "consumer" else None)
                if not zone:
                    return {"error": "which delivery area?"}
                o = lv.place_order(zone, args["sku"], int(args["qty"]), channel="assistant", user=self.sub)
                return lv.order_status(o.id)
            if name == "my_orders":
                return [lv.order_status(o) for o in lv.user_orders.get(self.sub, [])[:6]]
            if name == "track_order":
                oid = self._oid(args["order_id"])
                st = lv.order_status(oid)
                return st or {"error": f"order {oid} not found"}
            if name == "cancel_order":
                return lv.cancel_order(self._oid(args["order_id"]))
            if name == "company_overview":
                v = lv.supplier_view(self.entity)
                return {k: v[k] for k in ("company_name", "hubs", "today", "total", "recent_purchases")}
            if name == "demand_forecast":
                with lv.lock:
                    f = lv.services.cognitive.forecast(args["zone"], args["sku"])
                    why = lv.services.xai.forecast_explanation(args["zone"], args["sku"])["explanation"]
                return {**f, "area": lv.name(args["zone"]), "why": why}
            if name == "importer_overview":
                v = lv.importer_view(self.entity)
                return {k: v[k] for k in ("name", "kind", "site", "lead_time_days", "products", "today", "total",
                                          "by_company", "recent")}
            if name == "fleet_overview":
                v = lv.fleet_view(self.entity)
                return {k: v[k] for k in ("name", "today", "total", "busy", "offline", "vehicles")}
            if name == "set_vehicle_availability":
                veh = lv.twin.vehicle_by_id.get(args["vehicle"]) or lv.vehicle_for_driver(args["vehicle"])
                if veh is None or veh.owner != self.entity:
                    return {"error": "that vehicle is not in your fleet"}
                return lv.set_vehicle_online(veh.id, bool(args["online"]))
            if name == "driver_overview":
                v = lv.driver_view(self.entity)
                return {k: v[k] for k in ("vehicle", "current", "recent_trips", "share_rule")}
            if name == "set_my_availability":
                veh = lv.vehicle_for_driver(self.entity)
                return lv.set_vehicle_online(veh.id, bool(args["online"]))
            if name == "recent_decisions":
                rows = lv.decisions_for(self.role, self.sub if self.role == "consumer" else self.entity,
                                        int(args.get("limit") or 6))
                return [{"when": d["when"], "agent": d["agent"], "reason": d["explanation"]} for d in rows]
            if name == "platform_overview":
                d = lv.dashboard()
                return {"clock": d["clock"], "kpis": d["kpis"],
                        "hubs": {h: {"company": v["company_name"], "online": v["online"], "pending": v["pending_jobs"]}
                                 for h, v in d["hubs"].items()}}
        except Exception as exc:  # report tool errors to the model instead of failing the turn
            return {"error": f"{type(exc).__name__}: {exc}"}
        return {"error": "unknown tool"}

    @staticmethod
    def _oid(x: str) -> str:
        m = re.search(r"(\d{2,7})", str(x))
        return f"O{m.group(1)}" if m else str(x)


class RoleAssistant:
    """One question-answer turn with the frontier model, using the role's tools (at most a few tool rounds)."""

    def __init__(self, live, max_rounds: int = 5):
        self.lv = live
        self.max_rounds = max_rounds
        self._client = None
        self.rules = RuleParser()

    def system(self, user: dict[str, Any]) -> str:
        lv, role, ent = self.lv, user.get("role"), user.get("entity")
        who = {"consumer": lambda: f"The shopper's home delivery area is {lv.name(ent)} ({ent}).",
               "supplier": lambda: f"The company is {lv.company_name(ent)} ({ent}).",
               "importer": lambda: f"The firm is {lv.seller_name(ent)} ({ent}).",
               "fleet_owner": lambda: f"The fleet company is {lv.owner_name(ent)} ({ent}).",
               "driver": lambda: f"The driver is {ent}."}.get(role, lambda: "")()
        clk = lv.clock()
        return f"{ROLE_INTRO.get(role, ROLE_INTRO['admin'])} {who} Simulation time now: day {clk['day']}, {clk['time']}. {STYLE}"

    def ask(self, user: dict[str, Any], question: str, history: list[dict[str, str]] | None = None) -> dict[str, Any]:
        tools = Toolbox(self.lv, user)
        t0 = time.perf_counter()
        if not llm.available():
            out = self.fallback(tools, question)
            out.update(path="rules (no model configured)", seconds=round(time.perf_counter() - t0, 2))
            return out
        try:
            if self._client is None:
                self._client = llm.Claude()
            msgs = [m for m in (history or [])[-6:] if m.get("role") in ("user", "assistant") and m.get("content")]
            msgs.append({"role": "user", "content": question})
            used = []
            for _ in range(self.max_rounds):
                res = self._client.create(system=self.system(user), max_tokens=600, temperature=0.2,
                                          tools=tools.specs(), messages=msgs)
                calls = [b for b in res.content if getattr(b, "type", None) == "tool_use"]
                if res.stop_reason != "tool_use" or not calls:
                    text = "".join(getattr(b, "text", "") for b in res.content if getattr(b, "type", None) == "text")
                    return {"answer": text.strip(), "tools": used, "path": "frontier model",
                            "model": self._client.model, "seconds": round(time.perf_counter() - t0, 2)}
                msgs.append({"role": "assistant", "content": [
                    {"type": "text", "text": b.text} if b.type == "text" else
                    {"type": "tool_use", "id": b.id, "name": b.name, "input": dict(b.input)}
                    for b in res.content if b.type in ("text", "tool_use")]})
                results = []
                for c in calls:
                    out = tools.call(c.name, dict(c.input))
                    used.append({"tool": c.name, "input": dict(c.input)})
                    results.append({"type": "tool_result", "tool_use_id": c.id,
                                    "content": json.dumps(out, default=str)[:12000]})
                msgs.append({"role": "user", "content": results})
            return {"answer": "I could not finish that in time; please ask a narrower question.", "tools": used,
                    "path": "frontier model (round limit)", "seconds": round(time.perf_counter() - t0, 2)}
        except Exception as exc:  # Resilient AI: network or model failure -> rules
            out = self.fallback(tools, question)
            out.update(path=f"rules (model unavailable: {type(exc).__name__})", seconds=round(time.perf_counter() - t0, 2))
            return out

    # ---- keyword fallback (no model)
    def fallback(self, tools: Toolbox, q: str) -> dict[str, Any]:
        low = q.lower()
        role = tools.role
        req = self.rules.parse(q)
        if role == "consumer":
            if req["intent"] == "place_order" and req["sku"]:
                st = tools.call("place_order", {"sku": req["sku"], "qty": req["qty"] or 1, "zone": req["zone"]})
                if "error" in st:
                    return {"answer": st["error"], "tools": ["place_order"]}
                return {"answer": f"Order {st['order_id']}: {st['qty']} x {st['product']} from {st['company_name']} – "
                                  f"{st['hub_name']}, {_ngn(st['goods_ngn'] + st['delivery_quote_ngn'])} with delivery, "
                                  f"due {st['due']}.", "tools": ["place_order"]}
            if req["intent"] in ("track_order", "cancel_order") and req["order_id"]:
                name = "track_order" if req["intent"] == "track_order" else "cancel_order"
                st = tools.call(name, {"order_id": req["order_id"]})
                return {"answer": json.dumps(st, default=str)[:400], "tools": [name]}
            if req["sku"]:
                d = tools.call("compare_offers", {"sku": req["sku"], "zone": req["zone"]})
                best = d["offers"][0] if d.get("offers") else None
                return {"answer": (f"Cheapest {d['product']} to {d['area']}: {best['company_name']} – {best['hub_name']}, "
                                   f"{_ngn(best['total'])} with delivery, about {best['eta']} min.") if best else
                        "No hub has it in stock now.", "tools": ["compare_offers"]}
            orders = tools.call("my_orders", {})
            if orders:
                o = orders[0]
                return {"answer": f"Your latest order {o['order_id']} is {o['status']} (due {o['due']}).",
                        "tools": ["my_orders"]}
            return {"answer": "Tell me what to buy, e.g. 'two bags of rice to Yaba'.", "tools": []}
        if role == "driver":
            d = tools.call("driver_overview", {})
            v = d["vehicle"]
            if re.search(r"offline|rest|stop work", low):
                tools.call("set_my_availability", {"online": False})
                return {"answer": "You are now offline; no new routes will be awarded to you.", "tools": ["set_my_availability"]}
            if re.search(r"online|start work|ready", low):
                tools.call("set_my_availability", {"online": True})
                return {"answer": "You are online; your agent will bid for routes.", "tools": ["set_my_availability"]}
            return {"answer": f"Today: {v['today']['trips']} trips, fees {_ngn(v['today']['fees_ngn'])}, you keep "
                              f"{_ngn(v['today']['driver_ngn'])}. Total kept so far: {_ngn(v['total']['driver_ngn'])}. "
                              f"Now: {v['state']}.", "tools": ["driver_overview"]}
        if role == "fleet_owner":
            d = tools.call("fleet_overview", {})
            return {"answer": f"{d['name']}: {len(d['vehicles'])} vehicles, {d['busy']} on trips, {d['offline']} offline. "
                              f"Today: {d['today']['trips']} trips, fees {_ngn(d['today']['fees_ngn'])}, company share "
                              f"{_ngn(d['today']['owner_ngn'])}.", "tools": ["fleet_overview"]}
        if role == "supplier":
            d = tools.call("company_overview", {})
            low_stock = [(h["name"], p["name"], p["cover_days"]) for h in d["hubs"] for p in h["products"]]
            low_stock.sort(key=lambda x: x[2])
            h, p, c = low_stock[0]
            return {"answer": f"{d['company_name']} today: {d['today']['orders']} consumer orders, "
                              f"{_ngn(d['today']['goods_ngn'])}. Lowest cover: {p} at {h}, {c} days.",
                    "tools": ["company_overview"]}
        if role == "importer":
            d = tools.call("importer_overview", {})
            return {"answer": f"{d['name']}: {d['today']['orders']} orders today ({_ngn(d['today']['ngn'])}); "
                              f"{d['total']['orders']} in total ({_ngn(d['total']['ngn'])}).", "tools": ["importer_overview"]}
        d = tools.call("platform_overview", {})
        k = d["kpis"]
        return {"answer": f"On time {k['on_time_rate']:.0%}; {k['orders_total']} orders; {k['vehicles_busy']} of "
                          f"{k['vehicles_total']} vehicles busy.", "tools": ["platform_overview"]}
