"""Layer 6 — Services: the functions the agents and the application layer call.

Five service groups follow the supervisor's architecture: cognitive services (language understanding,
forecasting, route planning, ETA), XAI services (decision and forecast explanations), AI/ML/simulation services
(scenario runs and what-if comparisons), data services (stock, orders, knowledge-graph and retrieval queries),
and connection services (node status, outboxes, synchronisation statistics).
"""

from __future__ import annotations

import os
from typing import Any

from ..data.knowledge import RetrievalIndex, build_knowledge_graph, hubs_for_zone
from ..models import llm
from ..models.language import ClaudeParser, FrontierFirst, RuleParser
from ..models.routing import Stop, VehicleSpec, solve_vrp
from ..paradigm.xai_resilience import CircuitBreaker, explain_decision, explain_forecast, with_fallback


class CognitiveServices:
    def __init__(self, twin, controller, use_llm: bool = True):
        self.t, self.c = twin, controller
        self.llm_on = bool(use_llm and llm.available())
        self.parser = FrontierFirst(RuleParser(), ClaudeParser() if self.llm_on else None)
        self.rules = RuleParser()
        self.breaker = CircuitBreaker()

    def understand(self, text: str) -> tuple[dict[str, Any], str]:
        """Frontier model first; rules when it is unavailable, failing (circuit open) or slower than 20 s."""
        if not self.llm_on:
            return self.rules.parse(text), "rules (no model configured)"
        out, path = with_fallback(lambda: self.parser.llm.parse(text), lambda: self.rules.parse(text), self.breaker,
                                  timeout_s=20.0)
        return out, ("frontier model" if path.startswith("primary") else "rules " + path)

    def forecast(self, retailer: str, sku: str) -> dict[str, Any]:
        inv = self.c.inventory
        if (retailer, sku) not in inv.rates:
            inv._refresh(self.t.now_day())
        rate, sigma, ahead = inv.rates[(retailer, sku)]
        return {"retailer": retailer, "sku": sku, "rate_per_day": round(rate, 2), "error_scale": round(sigma, 2),
                "rate_next_4_days": round(ahead, 2)}

    def eta_minutes(self, a: str, b: str, vtype: str = "motorcycle") -> float:
        return round(self.t.expected_minutes(a, b, self.t.env.now, vtype), 1)

    def plan_routes(self, hub: str) -> list[dict[str, Any]]:
        """Preview the routes the Fleet Agent would build now (no dispatch)."""
        t, now = self.t, self.t.env.now
        jobs = [j for j in t.pending[hub] if j.kind == "consumer"]
        veh = t.idle_vehicles(hub, "consumer")
        stops = [Stop(j.dest, j.load(t.cfg), j.due - now if j.due else None, j) for j in jobs]
        routes = solve_vrp(hub, stops, [VehicleSpec(v, v.capacity, v.vtype) for v in veh],
                           lambda a, b, vt: t.expected_minutes(a, b, now, vt),
                           t.raw["network"]["service_time_min"])
        return [{"vehicle": veh[vi].id, "stops": [stops[i].node for i in seq],
                 "orders": [stops[i].ref.order.id for i in seq]} for vi, seq in routes]


class XAIServices:
    def __init__(self, twin, controller):
        self.t, self.c = twin, controller

    def decisions(self, agent: str | None = None, limit: int = 20) -> list[dict[str, Any]]:
        rows = [d for d in reversed(self.t.decision_log) if agent is None or d["agent"] == agent][:limit]
        return [{**d, "explanation": explain_decision(d)} for d in rows]

    @staticmethod
    def explain(d: dict[str, Any]) -> str:
        return explain_decision(d)

    def forecast_explanation(self, retailer: str, sku: str) -> dict[str, Any]:
        shap = self.c.inventory.explain_forecast(retailer, sku)
        return {"retailer": retailer, "sku": sku, "explanation": explain_forecast(shap), **shap}


class SimulationServices:
    def run(self, policy: str, scenario: str, seed: int) -> dict[str, Any]:
        from ..agents.agents import make_controller
        from ..config import load_config
        from ..physical.twin import Twin
        ctrl, sf = make_controller(policy, seed)
        m = Twin(load_config(), ctrl, scenario=scenario, seed=seed, store_and_forward=sf).run()
        m.pop("daily", None)
        return m


class DataServices:
    def __init__(self, twin):
        self.t = twin
        self.kg = build_knowledge_graph(twin.cfg)
        self.index = RetrievalIndex()

    def stock(self, node: str | None = None) -> dict[str, Any]:
        t = self.t
        if node in t.hubs:
            return {"node": node, "type": "hub", "stock": dict(t.hub_stock[node])}
        if node in t.retailers:
            return {"node": node, "type": "retailer", "platform_view": dict(t.view[node])}
        return {"hubs": {h: dict(t.hub_stock[h]) for h in t.hubs}}

    def availability(self, sku: str | None, zone: str | None) -> dict[str, Any]:
        t = self.t
        hubs = [h for h, _ in hubs_for_zone(self.kg, zone)] if zone else t.hubs
        skus = [sku] if sku else t.skus
        return {"zone": zone, "by_hub": {h: {s: max(0, int(t.hub_available(h, s))) for s in skus} for h in hubs},
                "online": {h: t.hub_online(h) for h in hubs}}

    def ask(self, question: str) -> list[dict[str, Any]]:
        return self.index.search(question)


class ConnectionServices:
    def __init__(self, twin):
        self.t = twin

    def status(self) -> dict[str, Any]:
        b = self.t.bus
        nodes = self.t.hubs + self.t.retailers
        return {"online": {n: b.is_online(n) for n in nodes}, "outbox": {n: b.pending(n) for n in nodes if b.pending(n)},
                "bus": dict(b.stats), "max_sync_delay_min": max(b.sync_delays) if b.sync_delays else 0.0}


class ServiceRegistry:
    def __init__(self, twin, controller, use_llm: bool = True):
        self.cognitive = CognitiveServices(twin, controller, use_llm)
        self.xai = XAIServices(twin, controller)
        self.simulation = SimulationServices()
        self.data = DataServices(twin)
        self.connection = ConnectionServices(twin)
