"""Capture screenshots of the dashboard, USSD simulator and mobile PWA for the thesis (Playwright + Chromium).

Usage: python experiments/screenshots.py   (starts the API on port 8766 with the rule parser)
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import httpx
from playwright.sync_api import sync_playwright

REPO = Path(__file__).resolve().parents[1]
FIG = REPO / "paper" / "figures"


def main() -> None:
    port = 8766
    env = {**os.environ, "AGENTIC_SCM_SLM": "0", "PYTHONPATH": str(REPO / "src")}
    proc = subprocess.Popen([sys.executable, "-m", "uvicorn", "agentic_scm.app.api:app", "--port", str(port),
                             "--log-level", "warning"], env=env, cwd=REPO)
    base = f"http://127.0.0.1:{port}"
    try:
        for _ in range(120):
            try:
                if httpx.get(base + "/api/v1/catalogue", timeout=2).status_code == 200:
                    break
            except Exception:
                time.sleep(1)
        tok = httpx.post(base + "/api/v1/auth/token", json={"username": "admin", "password": "admin"}).json()["access_token"]
        h = {"Authorization": f"Bearer {tok}"}
        # Build up some activity, take the Apapa hub offline (the Orchestrator reallocates its waiting orders),
        # then advance a little so that new assignments and dispatches also appear in the decision feed.
        httpx.post(base + "/api/v1/admin/advance?minutes=60", headers=h, timeout=120)
        httpx.post(base + "/api/v1/admin/node", json={"node": "H1", "online": False, "minutes": 120}, headers=h)
        httpx.post(base + "/api/v1/admin/advance?minutes=10", headers=h, timeout=120)
        with sync_playwright() as p:
            browser = p.chromium.launch()
            page = browser.new_page(viewport={"width": 1280, "height": 900}, device_scale_factor=1.5)
            page.goto(base + "/dashboard")
            page.wait_for_timeout(4500)
            page.mouse.move(0, 0)
            page.screenshot(path=str(FIG / "figure_4_7_dashboard.png"), full_page=True)
            m = browser.new_page(viewport={"width": 390, "height": 820}, device_scale_factor=2)
            m.goto(base + "/ussd")
            m.click("button:has-text('Dial')")
            m.wait_for_timeout(700)
            for reply in ("1", "1", "2", "Yaba"):
                m.fill("#in", reply)
                m.click("button:has-text('Send')")
                m.wait_for_timeout(700)
            m.screenshot(path=str(FIG / "figure_4_8_ussd.png"))
            a = browser.new_page(viewport={"width": 390, "height": 820}, device_scale_factor=2)
            a.goto(base + "/app")
            a.click("button:has-text('Sign in')")
            a.wait_for_timeout(800)
            a.fill("#msg", "Abeg bring two bag rice come Yaba")
            a.click("button:has-text('Send')")
            a.wait_for_timeout(1500)
            a.screenshot(path=str(FIG / "figure_4_9_mobile.png"))
            browser.close()
    finally:
        proc.terminate()
        proc.wait(timeout=20)
    print("screenshots written")


if __name__ == "__main__":
    main()
