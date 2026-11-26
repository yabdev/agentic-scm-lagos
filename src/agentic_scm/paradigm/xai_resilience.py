"""Layer 5 — AI design paradigms: explainability (XAI), lightweight edge AI, and Resilient AI.

* XAI: every agent decision is stored with structured reasons; ``explain_decision`` renders them in plain
  English, and ``explain_forecast`` turns LightGBM TreeSHAP contributions into the three strongest drivers.
* Lightweight edge AI: the forecaster, router and rules run on an ordinary CPU (``MODEL_BUDGETS``); only the
  language tasks call a frontier model over the network.
* Resilient AI: ``CircuitBreaker`` and ``with_fallback`` implement graceful degradation (the frontier model
  degrades to rules when the network or the model fails, and live travel times degrade to static estimates).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable

FEATURE_NAMES = {
    "dow": "day of the week", "event": "festive/event calendar", "lag7": "sales on the same day last week",
    "lag14": "sales two weeks ago", "mean7": "average of the last 7 days", "mean28": "average of the last 28 days",
    "series_mean": "long-run level of this item at this shop", "series_id": "item-and-shop identity",
    "h": "how far ahead the forecast looks",
}

MODEL_BUDGETS = {
    "demand_forecaster": {"max_model_mb": 5, "max_p95_ms": 50, "runs_on": "CPU"},
    "vehicle_router": {"max_p95_ms": 200, "runs_on": "CPU"},
    "language_model": {"runs_on": "frontier model over the network (Anthropic Claude); rules fallback on CPU",
                       "max_p95_ms": 20000},
}


def explain_forecast(shap: dict[str, Any], k: int = 3) -> str:
    parts = sorted(shap["contributions"].items(), key=lambda kv: -abs(kv[1]))[:k]
    phrases = []
    for name, v in parts:
        direction = "raised" if v > 0 else "lowered"
        phrases.append(f"{FEATURE_NAMES.get(name, name)} {direction} the forecast")
    return "; ".join(phrases) + "."


SKU_NAMES = {"rice_50kg": "rice (50 kg bags)", "veg_oil_5l": "vegetable oil (5 L)", "noodles_carton": "noodles (cartons)",
             "detergent_pack": "detergent (packs)", "water_bag": "sachet water (bags)", "tomato_basket": "tomatoes (baskets)"}


def _n(x: float | int | None) -> str:
    return "–" if x is None else f"N{x:,.0f}"


def explain_decision(d: dict[str, Any]) -> str:
    a = d.get("action")
    sku = SKU_NAMES.get(d.get("sku"), d.get("sku"))
    hub = d.get("hub_name") or d.get("hub")
    if a == "replenish":
        return (f"Sent {d['qty']} {sku} to the shop at {d.get('retailer_name', d['retailer'])}: its stock position "
                f"({d['position']}) fell to or below the reorder point ({d['reorder_point']}) set from a forecast "
                f"of {d['forecast_rate']} a day.")
    if a == "supplier_order":
        ev = " A calendar event falls within the lead time." if d.get("event_ahead") else ""
        return (f"{hub} reordered {d['qty']} {sku} from {d.get('seller_name', 'the importer')}: position {d['position']} "
                f"was at or below the reorder point {d['reorder_point']}.{ev}")
    if a == "buy_stock":
        if d["seller_name"] == d["cheapest"]:
            return (f"{d['company_name']} bought {d['qty']} {sku} for {hub} from {d['seller_name']} at {_n(d['unit'])} each, "
                    f"the cheapest of {d['quotes']} quotes; it should arrive within {d['lead_p90']} days and stock covers "
                    f"{d['cover_days']} days.")
        return (f"{d['company_name']} bought {d['qty']} {sku} for {hub} from {d['seller_name']} at {_n(d['unit'])} each, "
                f"not the cheapest ({d['cheapest']}, {_n(d['cheapest_unit'])}): stock covers only {d['cover_days']} days and "
                f"the cheaper delivery can take {d['cheapest_lead_p90']} days.")
    if a == "reprice":
        direction = "raised" if d["new"] > d["old"] else "cut"
        return (f"{d['company_name']} {direction} {sku} at {hub} to {_n(d['new_price'])} ({d['new']:.0%} of list): "
                f"stock covers {d['cover_days']} days against a plan of {d.get('target_days', '?')} days.")
    if a == "assign_order":
        if d.get("total") is not None:
            nxt = (f" Next best: {d['next_name']} at {_n(d['next_total'])}." if d.get("next_name") else "")
            return (f"Order {d['order']}: {d['qty']} {sku} to {d.get('zone_name', d['zone'])} bought from "
                    f"{d['company_name']} – {d['hub_name']} for {_n(d['total'])} including delivery, arriving in about "
                    f"{d['eta_min']} min; {d['offers']} offers compared ({d['rule']}).{nxt}")
        scores = d.get("eta_scores")
        extra = f" Estimated minutes (travel + queue) by hub: {scores}." if scores else ""
        return f"Order {d['order']} assigned to hub {d['hub']} using the rule '{d['rule']}'.{extra}"
    if a == "award":
        nxt = f"; next bid {_n(d['next_bid'])}" if d.get("next_bid") else ""
        return (f"Route from {hub} via {' -> '.join(d['stops'])} awarded to {d['driver']} for {_n(d['bid'])}, the lowest "
                f"of {d['bids']} bid{'s' if d['bids'] != 1 else ''}{nxt}.")
    if a == "reallocate":
        return (f"Order {d['order']} moved from {d.get('from_name', d['from_hub'])} to {d.get('to_name', d['to_hub'])} "
                f"because {d['reason']}.")
    if a == "dispatch":
        who = f" ({d['driver']})" if d.get("driver") else ""
        return (f"Vehicle {d['vehicle']}{who} left {hub} with {d['jobs']} job{'s' if d['jobs'] != 1 else ''} via "
                f"{' -> '.join(d['stops'])}.")
    if a in ("hub_offline", "hub_online"):
        return f"{hub} reported {'offline' if a == 'hub_offline' else 'back online'}."
    if a == "availability":
        return f"{d['driver']} went {'online' if d['online'] else 'offline'}."
    if a == "retrain_forecaster":
        return f"Demand forecaster retrained on {d['rows']} observations (day {d['day']})."
    return str(d)


@dataclass
class CircuitBreaker:
    """Opens after ``threshold`` failures within ``window_s``; half-opens after ``cooldown_s``."""

    threshold: int = 3
    window_s: float = 60.0
    cooldown_s: float = 30.0
    failures: list[float] = field(default_factory=list)
    opened_at: float | None = None

    def allow(self) -> bool:
        if self.opened_at is None:
            return True
        if time.monotonic() - self.opened_at >= self.cooldown_s:
            self.opened_at = None
            self.failures.clear()
            return True
        return False

    def record(self, ok: bool) -> None:
        now = time.monotonic()
        if ok:
            self.failures.clear()
            return
        self.failures = [t for t in self.failures if now - t < self.window_s] + [now]
        if len(self.failures) >= self.threshold:
            self.opened_at = now


def with_fallback(primary: Callable[[], Any], fallback: Callable[[], Any], breaker: CircuitBreaker | None = None,
                  timeout_s: float | None = None) -> tuple[Any, str]:
    """Run ``primary``; on exception, slowness, or an open breaker, return ``fallback()``."""
    if breaker is not None and not breaker.allow():
        return fallback(), "fallback (circuit open)"
    t0 = time.perf_counter()
    try:
        out = primary()
        ok = timeout_s is None or (time.perf_counter() - t0) <= timeout_s
        if breaker is not None:
            breaker.record(ok)
        return out, "primary" if ok else "primary (slow)"
    except Exception:
        if breaker is not None:
            breaker.record(False)
        return fallback(), "fallback (error)"
