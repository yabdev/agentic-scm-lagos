import pytest
from fastapi.testclient import TestClient

from agentic_scm.app import api


@pytest.fixture(scope="module")
def client():
    api.reset_live(use_llm=False, seed=11)
    return TestClient(api.app)


def tok(client, user):
    r = client.post("/api/v1/auth/token", json={"username": user, "password": user})
    assert r.status_code == 200
    return {"Authorization": f"Bearer {r.json()['access_token']}"}


def test_authentication_required_and_bad_credentials_rejected(client):
    assert client.get("/api/v1/inventory/stock").status_code == 401
    assert client.post("/api/v1/auth/token", json={"username": "admin", "password": "x"}).status_code == 401


def test_role_based_access_control(client):
    consumer, fleet, retailer = tok(client, "consumer1"), tok(client, "swiftride"), tok(client, "retailer1")
    assert client.get("/api/v1/fleet/vehicles", headers=consumer).status_code == 403
    assert client.get("/api/v1/fleet/vehicles", headers=fleet).status_code == 200
    assert client.get("/api/v1/inventory/stock", headers=fleet).status_code == 403
    assert client.get("/api/v1/inventory/stock", headers=retailer).status_code == 200
    assert client.post("/api/v1/admin/advance", headers=retailer).status_code == 403


def test_order_track_cancel_flow(client):
    h = tok(client, "consumer1")
    r = client.post("/api/v1/consumer/orders", json={"zone": "R06", "sku": "rice_50kg", "qty": 2}, headers=h)
    assert r.status_code == 200
    oid = r.json()["order_id"]
    assert client.get(f"/api/v1/consumer/orders/{oid}", headers=h).json()["status"] in ("assigned", "dispatched")
    c = client.post(f"/api/v1/consumer/orders/{oid}/cancel", headers=h).json()
    assert c["ok"] or "already" in c["reason"]


def test_pidgin_message_places_order(client):
    h = tok(client, "consumer1")
    r = client.post("/api/v1/consumer/messages", json={"text": "Abeg bring two bag rice come Yaba"}, headers=h).json()
    assert r["understood"]["intent"] == "place_order" and r["order"]["qty"] == 2 and r["order"]["zone"] == "R06"


def test_ussd_session_places_order_within_screen_limit(client):
    def step(text):
        r = client.post("/api/v1/ussd", data={"sessionId": "s1", "phoneNumber": "+2348030000000", "text": text})
        assert r.status_code == 200 and len(r.text) <= 182
        return r.text
    assert step("").startswith("CON")
    assert "product" in step("1")
    assert step("1*1*2").startswith("CON")
    assert "Confirm" in step("1*1*2*Yaba")
    assert step("1*1*2*Yaba*1").startswith("END Order O")


def test_hub_outage_triggers_reallocation_and_explanations(client):
    admin = tok(client, "admin")
    client.post("/api/v1/admin/node", json={"node": "H2", "online": False, "minutes": 60}, headers=admin)
    st = client.get("/api/v1/system/status", headers=admin).json()
    assert st["online"]["H2"] is False
    client.post("/api/v1/admin/advance?minutes=90", headers=admin)
    assert client.get("/api/v1/system/status", headers=admin).json()["online"]["H2"] is True
    dec = client.get("/api/v1/agents/decisions?limit=50", headers=admin).json()
    assert dec and all(d["explanation"] for d in dec)


def test_forecast_endpoint_returns_explanation(client):
    h = tok(client, "retailer1")
    r = client.get("/api/v1/inventory/forecast/R01/rice_50kg", headers=h).json()
    assert r["rate_per_day"] > 0 and "forecast" in r["why"]


def test_static_pages_served(client):
    for path in ("/dashboard", "/ussd", "/app", "/manifest.webmanifest", "/sw.js"):
        assert client.get(path).status_code == 200


def test_every_role_has_a_screen_and_cannot_see_the_others(client):
    pages = {"consumer1": "/api/v2/consumer/home", "eko": "/api/v2/supplier/home", "atlantic": "/api/v2/importer/home",
             "swiftride": "/api/v2/fleet/home", "tunde": "/api/v2/driver/home"}
    for user, path in pages.items():
        h = tok(client, user)
        assert client.get(path, headers=h).status_code == 200
        assert client.get("/api/v2/map", headers=h).status_code == 200
        for other in set(pages.values()) - {path}:
            assert client.get(other, headers=h).status_code == 403


def test_consumer_agent_buys_cheapest_feasible_offer(client):
    h = tok(client, "consumer2")
    offers = client.get("/api/v2/consumer/offers?sku=veg_oil_5l&qty=1", headers=h).json()
    o = client.post("/api/v2/consumer/orders", json={"sku": "veg_oil_5l", "qty": 1}, headers=h).json()
    best = min((x for x in offers if x["feasible"]), key=lambda x: (x["total"], x["eta"]))
    assert o["hub"] == best["hub"] and o["unit_price"] == best["unit_price"] and "cheapest" in o["agent_reason"]


def test_driver_can_go_offline_and_fleet_owner_controls_only_its_vehicles(client):
    d = tok(client, "tunde")
    assert client.post("/api/v2/driver/availability", json={"online": False}, headers=d).json()["online"] is False
    assert client.get("/api/v2/driver/home", headers=d).json()["vehicle"]["online"] is False
    client.post("/api/v2/driver/availability", json={"online": True}, headers=d)
    f2 = tok(client, "kobo")
    mine = client.get("/api/v2/fleet/home", headers=f2).json()["vehicles"][0]["id"]
    assert client.post("/api/v2/fleet/availability", json={"vehicle": mine, "online": True}, headers=f2).status_code == 200
    other = client.get("/api/v2/fleet/home", headers=tok(client, "swiftride")).json()["vehicles"][0]["id"]
    assert client.post("/api/v2/fleet/availability", json={"vehicle": other, "online": False}, headers=f2).status_code == 404


def test_ask_your_agent_answers_without_a_model_using_role_tools(client):
    r = client.post("/api/v2/ask", json={"question": "How much I don make today?"}, headers=tok(client, "tunde")).json()
    assert r["path"].startswith("rules") and "kept" in r["answer"]
    r = client.post("/api/v2/ask", json={"question": "Abeg bring one bag rice come Yaba"}, headers=tok(client, "consumer1")).json()
    assert r["answer"].startswith("Order O")


def test_assistant_tools_are_limited_by_role(client):
    from agentic_scm.app.assistant import Toolbox
    lv = api.live()
    driver = Toolbox(lv, {"role": "driver", "entity": "Tunde Bakare", "sub": "tunde"})
    assert "place_order" not in driver.allowed() and "driver_overview" in driver.allowed()
    assert "error" in driver.call("place_order", {"sku": "rice_50kg", "qty": 1})
    consumer = Toolbox(lv, {"role": "consumer", "entity": "R06", "sub": "consumer1"})
    assert "company_overview" not in consumer.allowed() and "compare_offers" in consumer.allowed()


def test_assistant_tool_loop_with_a_stub_model(client, monkeypatch):
    """The model's tool calls are executed with the role's tools and the final text is returned."""
    from types import SimpleNamespace as NS
    from agentic_scm.app import assistant as A
    calls = []

    class Stub:
        model = "stub"

        def create(self, **kw):
            calls.append(kw)
            if len(calls) == 1:
                return NS(stop_reason="tool_use", content=[NS(type="tool_use", id="t1", name="driver_overview", input={})])
            res = kw["messages"][-1]["content"][0]
            assert res["type"] == "tool_result" and "Tunde Bakare" in res["content"]
            return NS(stop_reason="end_turn", content=[NS(type="text", text="You don make plenty today.")])

    monkeypatch.setattr(A.llm, "available", lambda: True)
    ra = A.RoleAssistant(api.live())
    ra._client = Stub()
    out = ra.ask({"role": "driver", "entity": "Tunde Bakare", "sub": "tunde"}, "How much I don make?")
    assert out["answer"] == "You don make plenty today." and out["tools"][0]["tool"] == "driver_overview"
    assert {t["name"] for t in calls[0]["tools"]} == A.Toolbox(api.live(), {"role": "driver"}).allowed()
