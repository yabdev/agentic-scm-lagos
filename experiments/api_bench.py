"""Platform performance — API latency and throughput under concurrent load (single uvicorn worker; the language
model is switched off so that the measurement is of the platform, not of the remote model).

Starts the API in a subprocess, signs in demo users, then runs C concurrent clients that each issue a mix of
requests (place order 30%, track 30%, stock query 20%, USSD step 20%) for a fixed number of requests.
A short warm-up run is discarded first, so first-request initialisation is not counted.

Usage: python experiments/api_bench.py --clients 20 --requests 50
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path

import httpx

REPO = Path(__file__).resolve().parents[1]


async def client_loop(base: str, tokens: dict, n: int, lat: dict, errors: list, seed: int) -> None:
    rnd = random.Random(seed)
    zones = [f"R{i:02d}" for i in range(1, 21)]
    skus = ["rice_50kg", "veg_oil_5l", "noodles_carton", "detergent_pack", "water_bag", "tomato_basket"]
    async with httpx.AsyncClient(base_url=base, timeout=30) as c:
        orders: list[str] = []
        for i in range(n):
            r = rnd.random()
            t0 = time.perf_counter()
            try:
                if r < 0.3 or not orders:
                    kind = "place_order"
                    resp = await c.post("/api/v1/consumer/orders", headers=tokens["consumer"],
                                        json={"zone": rnd.choice(zones), "sku": rnd.choice(skus), "qty": rnd.randint(1, 3)})
                    if resp.status_code == 200:
                        orders.append(resp.json()["order_id"])
                elif r < 0.6:
                    kind = "track"
                    resp = await c.get(f"/api/v1/consumer/orders/{rnd.choice(orders)}", headers=tokens["consumer"])
                elif r < 0.8:
                    kind = "stock_query"
                    resp = await c.get("/api/v1/consumer/availability", headers=tokens["consumer"],
                                       params={"sku": rnd.choice(skus), "zone": rnd.choice(zones)})
                else:
                    kind = "ussd"
                    resp = await c.post("/api/v1/ussd", data={"sessionId": f"b{seed}-{i}", "phoneNumber": "+2348000000000",
                                                              "text": "1*2*1"})
                ok = resp.status_code == 200
            except Exception:
                ok, kind = False, "error"
            lat.setdefault(kind, []).append((time.perf_counter() - t0) * 1000)
            if not ok:
                errors.append(kind)


def pct(xs, q):
    s = sorted(xs)
    return s[int(round(q * (len(s) - 1)))]


async def run(base: str, clients: int, requests: int) -> dict:
    async with httpx.AsyncClient(base_url=base, timeout=30) as c:
        tokens = {}
        for role, user in (("consumer", "consumer1"), ("admin", "admin")):
            r = await c.post("/api/v1/auth/token", json={"username": user, "password": user})
            tokens[role] = {"Authorization": f"Bearer {r.json()['access_token']}"}
    lat: dict = {}
    errors: list = []
    t0 = time.perf_counter()
    await asyncio.gather(*[client_loop(base, tokens, requests, lat, errors, s) for s in range(clients)])
    wall = time.perf_counter() - t0
    allms = [x for v in lat.values() for x in v]
    return {"clients": clients, "requests": len(allms), "errors": len(errors), "wall_s": wall,
            "throughput_rps": len(allms) / wall, "p50_ms": statistics.median(allms), "p95_ms": pct(allms, 0.95),
            "by_kind": {k: {"n": len(v), "p50_ms": statistics.median(v), "p95_ms": pct(v, 0.95)} for k, v in lat.items()}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clients", type=int, nargs="+", default=[1, 10, 25])
    ap.add_argument("--requests", type=int, default=40)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--out", default=str(REPO / "results" / "platform"))
    a = ap.parse_args()
    env = {**os.environ, "AGENTIC_SCM_LLM": "0", "PYTHONPATH": str(REPO / "src")}
    proc = subprocess.Popen([sys.executable, "-m", "uvicorn", "agentic_scm.app.api:app", "--port", str(a.port),
                             "--log-level", "warning"], env=env, cwd=REPO)
    base = f"http://127.0.0.1:{a.port}"
    try:
        for _ in range(120):
            try:
                if httpx.get(base + "/api/v1/catalogue", timeout=2).status_code == 200:
                    break
            except Exception:
                time.sleep(1)
        httpx.get(base + "/dashboard")
        asyncio.run(run(base, 2, 20))  # warm-up (first-request initialisation), discarded
        results = [asyncio.run(run(base, c, a.requests)) for c in a.clients]
    finally:
        proc.terminate()
        proc.wait(timeout=20)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "api_bench.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    for r in results:
        print({k: (round(v, 1) if isinstance(v, float) else v) for k, v in r.items() if k != "by_kind"})


if __name__ == "__main__":
    main()
