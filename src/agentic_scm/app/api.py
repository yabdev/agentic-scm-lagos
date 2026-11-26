"""Layer 8 — Application layer: REST API gateway, operations dashboard, USSD simulator, and the mobile app with a
screen for every role (consumer, supplier company, importer/manufacturer, fleet owner, driver).

Run:  uvicorn agentic_scm.app.api:app --port 8000   (then open http://localhost:8000/)
Environment: ANTHROPIC_API_KEY (or a .env file) enables the frontier model; AGENTIC_SCM_LLM=0 forces the rules;
AGENTIC_SCM_SCENARIO selects the live scenario (normal, power, connectivity, traffic, surge);
AGENTIC_SCM_AUTOPLAY=1 advances the clock.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, Form, HTTPException, Query
from fastapi.responses import FileResponse, PlainTextResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ..models.language import CATALOGUE
from . import ussd
from .assistant import RoleAssistant
from .auth import DEMO_USERS, issue_token, require
from .live import LiveSystem

STATIC = Path(__file__).resolve().parent / "static"

app = FastAPI(title="LagosChain Agentic Marketplace API", version="2.0.0",
              description="Agentic Supply Chain for Smart Cities — Lagos case study (UNILAG MIT prototype). "
                          "Every role has an agent; every agent connects through the Orchestrator.")
_live: LiveSystem | None = None
_assistant: RoleAssistant | None = None


def live() -> LiveSystem:
    global _live
    if _live is None:
        _live = LiveSystem(scenario=os.environ.get("AGENTIC_SCM_SCENARIO", "normal"))
        if os.environ.get("AGENTIC_SCM_AUTOPLAY") == "1":
            _live.autoplay()
    return _live


def reset_live(**kwargs) -> LiveSystem:
    global _live, _assistant
    _live = LiveSystem(**kwargs)
    _assistant = None
    return _live


def assistant() -> RoleAssistant:
    global _assistant
    if _assistant is None or _assistant.lv is not live():
        _assistant = RoleAssistant(live())
    return _assistant


class TokenRequest(BaseModel):
    username: str
    password: str


class OrderRequest(BaseModel):
    zone: str = Field(..., examples=["R06"])
    sku: str = Field(..., examples=["rice_50kg"])
    qty: int = Field(1, ge=1, le=50)
    channel: str = "api"


class NLRequest(BaseModel):
    text: str = Field(..., examples=["Abeg bring two bag rice come Yaba"])


class ReorderRequest(BaseModel):
    retailer: str
    sku: str
    qty: int = Field(..., ge=1)


class NodeRequest(BaseModel):
    node: str
    online: bool = False
    minutes: float | None = 60


class SimRequest(BaseModel):
    policy: str = "A1"
    scenario: str = "normal"
    seed: int = 1


class AskRequest(BaseModel):
    question: str = Field(..., examples=["How much I don make today?"])
    history: list[dict[str, str]] = Field(default_factory=list)


class MarketOrder(BaseModel):
    sku: str = Field(..., examples=["rice_50kg"])
    qty: int = Field(1, ge=1, le=50)
    zone: str | None = Field(None, examples=["R06"])


class Availability(BaseModel):
    online: bool
    vehicle: str | None = None


# ------------------------------------------------------------------ auth
@app.post("/api/v1/auth/token", tags=["auth"])
def token(req: TokenRequest) -> dict:
    return issue_token(req.username, req.password)


# ------------------------------------------------------------- inventory
@app.get("/api/v1/inventory/stock", tags=["inventory"])
def stock(node: str | None = None, user=Depends(require("inventory_read"))) -> dict:
    return live().services.data.stock(node)


@app.get("/api/v1/inventory/forecast/{retailer}/{sku}", tags=["inventory"])
def forecast(retailer: str, sku: str, user=Depends(require("inventory_read"))) -> dict:
    lv = live()
    try:
        with lv.lock:
            return {**lv.services.cognitive.forecast(retailer, sku),
                    "why": lv.services.xai.forecast_explanation(retailer, sku)["explanation"]}
    except KeyError as exc:
        raise HTTPException(404, "unknown retailer or product") from exc


@app.post("/api/v1/inventory/reorder", tags=["inventory"])
def reorder(req: ReorderRequest, user=Depends(require("inventory_write"))) -> dict:
    lv = live()
    with lv.lock:
        t = lv.twin
        if req.retailer not in t.retailers or req.sku not in t.skus:
            raise HTTPException(404, "unknown retailer or product")
        job = t.create_replen(t.home_hub[req.retailer], req.retailer, req.sku, req.qty)
        t.log_decision("human", "manual_reorder", {"retailer": req.retailer, "sku": req.sku, "qty": req.qty,
                                                    "by": user["sub"]})
        return {"job": job.id, "hub": job.hub, "status": "queued for the Fleet Agent"}


# ----------------------------------------------------------------- fleet
@app.get("/api/v1/fleet/vehicles", tags=["fleet"])
def vehicles(user=Depends(require("fleet_read"))) -> list[dict]:
    lv = live()
    return [{"id": v.id, "type": v.vtype, "hub": v.hub, "capacity": v.capacity, "busy": v.busy, "km": round(v.km, 1),
             "trips": v.trips} for v in lv.twin.vehicles]


@app.get("/api/v1/fleet/routes/plan/{hub}", tags=["fleet"])
def plan(hub: str, user=Depends(require("fleet_read"))) -> dict:
    lv = live()
    if hub not in lv.twin.hubs:
        raise HTTPException(404, "unknown hub")
    with lv.lock:
        return {"hub": hub, "routes": lv.services.cognitive.plan_routes(hub)}


@app.get("/api/v1/fleet/traffic", tags=["fleet"])
def traffic(origin: str, dest: str, vtype: str = "motorcycle", user=Depends(require("fleet_read"))) -> dict:
    lv = live()
    try:
        return {"origin": origin, "dest": dest, "vtype": vtype, "eta_min": lv.services.cognitive.eta_minutes(origin, dest, vtype)}
    except KeyError as exc:
        raise HTTPException(404, "unknown node or vehicle type") from exc


# -------------------------------------------------------------- consumer
@app.post("/api/v1/consumer/orders", tags=["consumer"])
def create_order(req: OrderRequest, user=Depends(require("consumer_order"))) -> dict:
    lv = live()
    try:
        o = lv.place_order(req.zone, req.sku, req.qty, req.channel)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    return lv.order_status(o.id)


@app.post("/api/v1/consumer/messages", tags=["consumer"])
def message(req: NLRequest, user=Depends(require("consumer_order"))) -> dict:
    """Natural-language intake (English, Nigerian Pidgin, mixed): the frontier model, with rules as fallback."""
    lv = live()
    parsed, path = lv.services.cognitive.understand(req.text)
    intent = parsed["intent"]
    out: dict[str, Any] = {"understood": parsed, "parser_path": path}
    if intent == "place_order":
        zone = parsed["zone"] or user.get("entity") or None
        if parsed["sku"] is None or zone is None:
            out["reply"] = "Please tell me the product and the delivery area."
            return out
        o = lv.place_order(zone, parsed["sku"], parsed["qty"] or 1, "whatsapp", req.text, user=user.get("sub"))
        st = lv.order_status(o.id)
        out["order"] = st
        out["reply"] = (f"Order {o.id} received: {o.qty} x {CATALOGUE['products'][o.sku]} to {CATALOGUE['zones'][zone]} "
                        f"from {st['company_name']} – {st['hub_name']}, N{st['goods_ngn'] + st['delivery_quote_ngn']:,.0f} "
                        f"with delivery, due {st['due']}.")
    elif intent == "track_order":
        st = lv.order_status(parsed["order_id"]) if parsed["order_id"] else None
        out["order"] = st
        out["reply"] = (f"Order {st['order_id']} is {st['status']}." if st else "Please send your order number, e.g. O123.")
    elif intent == "cancel_order":
        res = lv.cancel_order(parsed["order_id"]) if parsed["order_id"] else {"ok": False, "reason": "no order number"}
        out["result"] = res
        out["reply"] = "Order cancelled." if res["ok"] else f"Could not cancel: {res['reason']}."
    elif intent == "check_stock":
        out["availability"] = lv.services.data.availability(parsed["sku"], parsed["zone"])
        out["reply"] = "Here is what the hubs serving that area have now."
    else:
        out["reply"] = "Sorry, I did not understand. You can order, track, cancel, or ask about stock."
        out["knowledge"] = lv.services.data.ask(req.text)
    return out


@app.get("/api/v1/consumer/orders/{order_id}", tags=["consumer"])
def track(order_id: str, user=Depends(require("track"))) -> dict:
    st = live().order_status(order_id)
    if st is None:
        raise HTTPException(404, "order not found")
    return st


@app.post("/api/v1/consumer/orders/{order_id}/cancel", tags=["consumer"])
def cancel(order_id: str, user=Depends(require("consumer_order"))) -> dict:
    return live().cancel_order(order_id)


@app.get("/api/v1/consumer/availability", tags=["consumer"])
def availability(sku: str | None = None, zone: str | None = None, user=Depends(require("stock_query"))) -> dict:
    return live().services.data.availability(sku, zone)


# ------------------------------------------------------------ marketplace (v2)
@app.get("/api/v2/me", tags=["marketplace"])
def me(user=Depends(require("market"))) -> dict:
    lv = live()
    role, ent = user["role"], user.get("entity")
    label = {"consumer": lambda: f"Shopper in {lv.name(ent)}", "retailer": lambda: f"Shop at {lv.name(ent)}",
             "supplier": lambda: lv.company_name(ent), "importer": lambda: lv.seller_name(ent),
             "fleet_owner": lambda: lv.owner_name(ent), "driver": lambda: ent}.get(role, lambda: "Platform operator")()
    return {"user": user["sub"], "role": role, "entity": ent, "label": label, "clock": lv.clock(),
            "llm": lv.services.cognitive.llm_on}


@app.get("/api/v2/demo-users", tags=["marketplace"])
def demo_users() -> dict:
    """Demo accounts by role (prototype only; the password is the username)."""
    out: dict[str, list] = {}
    for u, (_, role, ent) in DEMO_USERS.items():
        out.setdefault(role, []).append({"username": u, "entity": ent})
    return out


@app.get("/api/v2/map", tags=["marketplace"])
def market_map(user=Depends(require("market"))) -> dict:
    return live().map_state()


@app.get("/api/v2/consumer/home", tags=["marketplace"])
def consumer_home(zone: str | None = None, user=Depends(require("consumer"))) -> dict:
    return live().consumer_view(user["sub"], zone or user.get("entity") or "R06")


@app.get("/api/v2/consumer/offers", tags=["marketplace"])
def consumer_offers(sku: str, zone: str | None = None, qty: int = Query(1, ge=1, le=50),
                    user=Depends(require("market"))) -> list:
    lv = live()
    z = zone or user.get("entity") or "R06"
    if z not in lv.twin.retailers or sku not in lv.twin.skus:
        raise HTTPException(404, "unknown zone or product")
    return lv.offers(z, sku, qty)


@app.post("/api/v2/consumer/orders", tags=["marketplace"])
def consumer_buy(req: MarketOrder, user=Depends(require("consumer_order"))) -> dict:
    lv = live()
    try:
        o = lv.place_order(req.zone or user.get("entity") or "R06", req.sku, req.qty, "app", user=user["sub"])
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    return lv.order_status(o.id)


@app.get("/api/v2/supplier/home", tags=["marketplace"])
def supplier_home(company: str | None = None, user=Depends(require("supplier"))) -> dict:
    c = user.get("entity") if user["role"] == "supplier" else (company or "C1")
    return live().supplier_view(c)


@app.get("/api/v2/importer/home", tags=["marketplace"])
def importer_home(seller: str | None = None, user=Depends(require("importer"))) -> dict:
    u = user.get("entity") if user["role"] == "importer" else (seller or "U1")
    return live().importer_view(u)


@app.get("/api/v2/fleet/home", tags=["marketplace"])
def fleet_home(owner: str | None = None, user=Depends(require("fleet_owner"))) -> dict:
    o = user.get("entity") if user["role"] == "fleet_owner" else (owner or "F1")
    return live().fleet_view(o)


@app.post("/api/v2/fleet/availability", tags=["marketplace"])
def fleet_availability(req: Availability, user=Depends(require("fleet_owner"))) -> dict:
    lv = live()
    v = lv.twin.vehicle_by_id.get(req.vehicle or "")
    if v is None or (user["role"] == "fleet_owner" and v.owner != user.get("entity")):
        raise HTTPException(404, "vehicle not in your fleet")
    return lv.set_vehicle_online(v.id, req.online)


@app.get("/api/v2/driver/home", tags=["marketplace"])
def driver_home(driver: str | None = None, user=Depends(require("driver"))) -> dict:
    d = user.get("entity") if user["role"] == "driver" else (driver or "Tunde Bakare")
    return live().driver_view(d)


@app.post("/api/v2/driver/availability", tags=["marketplace"])
def driver_availability(req: Availability, user=Depends(require("driver"))) -> dict:
    lv = live()
    v = lv.vehicle_for_driver(user.get("entity") or "")
    if v is None:
        raise HTTPException(404, "no vehicle for this driver")
    return lv.set_vehicle_online(v.id, req.online)


@app.get("/api/v2/decisions", tags=["marketplace"])
def my_decisions(limit: int = Query(12, le=50), user=Depends(require("market"))) -> list:
    lv = live()
    ent = user["sub"] if user["role"] == "consumer" else user.get("entity")
    return lv.decisions_for(user["role"], ent, limit)


@app.post("/api/v2/ask", tags=["marketplace"])
def ask(req: AskRequest, user=Depends(require("market"))) -> dict:
    """Ask your agent: the frontier model answers with the role's tools (rules fallback without a model)."""
    return assistant().ask(user, req.question, req.history)


# ------------------------------------------------------------------- USSD
@app.post("/api/v1/ussd", response_class=PlainTextResponse, tags=["ussd"])
def ussd_endpoint(sessionId: str = Form(...), phoneNumber: str = Form(...), text: str = Form(""),
                  serviceCode: str = Form("*384*55#")) -> str:
    return ussd.handle(live(), sessionId, phoneNumber, text)


# ------------------------------------------------------- agents, platform
@app.get("/api/v1/agents/decisions", tags=["agents"])
def decisions(agent: str | None = None, limit: int = Query(20, le=200), user=Depends(require("decisions"))) -> list:
    return live().services.xai.decisions(agent, limit)


@app.get("/api/v1/system/status", tags=["platform"])
def system_status(user=Depends(require("operate"))) -> dict:
    lv = live()
    return {"clock": lv.clock(), **lv.services.connection.status()}


@app.get("/api/v1/dashboard/state", tags=["platform"])
def dashboard_state(user=Depends(require("fleet_read"))) -> dict:
    return live().dashboard()


@app.post("/api/v1/admin/advance", tags=["platform"])
def advance(minutes: float = Query(60, gt=0, le=1440), user=Depends(require("operate"))) -> dict:
    return live().advance(minutes)


@app.post("/api/v1/admin/node", tags=["platform"])
def node(req: NodeRequest, user=Depends(require("operate"))) -> dict:
    lv = live()
    if req.node not in lv.twin.cfg.ids:
        raise HTTPException(404, "unknown node")
    return lv.set_node(req.node, req.online, req.minutes)


@app.post("/api/v1/simulation/run", tags=["simulation"])
def simulate(req: SimRequest, user=Depends(require("simulate"))) -> dict:
    return live().services.simulation.run(req.policy, req.scenario, req.seed)


@app.get("/api/v1/catalogue", tags=["platform"])
def catalogue() -> dict:
    return CATALOGUE


# ----------------------------------------------------------------- static
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse("/dashboard")


@app.get("/dashboard", include_in_schema=False)
def dashboard_page():
    return FileResponse(STATIC / "dashboard.html")


@app.get("/ussd", include_in_schema=False)
def ussd_page():
    return FileResponse(STATIC / "ussd.html")


@app.get("/app", include_in_schema=False)
def pwa_page():
    return FileResponse(STATIC / "app.html")


@app.get("/manifest.webmanifest", include_in_schema=False)
def manifest():
    return FileResponse(STATIC / "manifest.webmanifest", media_type="application/manifest+json")


@app.get("/sw.js", include_in_schema=False)
def sw():
    return FileResponse(STATIC / "sw.js", media_type="application/javascript")
