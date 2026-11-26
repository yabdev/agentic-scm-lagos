# User and Installation Guide — LagosChain Agentic Marketplace Prototype (v2)

## Quick start on Windows (one click)

1. Put your Anthropic API key in a text file named `.env` in the project folder (the folder that contains `run_demo.bat`), with one line:

   ```
   ANTHROPIC_API_KEY=sk-ant-...
   ```

   Do not share this file or commit it to Git. Without it, everything still works, but message reading and "ask your agent" use the rules fallback.
2. Double-click `run_demo.bat`. The first run creates a Python environment in `%LOCALAPPDATA%\AgenticSCM\venv` (outside OneDrive) and installs the packages, which takes a few minutes; after an update it reinstalls once. Later runs start in seconds.
3. The browser opens the operations dashboard and the mobile app. The simulated clock runs by itself (one simulated hour every 12 seconds). Close the black window to stop the system.

Python 3.10 or later must be installed and on the PATH, and the computer needs internet access for the map tiles and the frontier model.

## 1. Install (Windows, macOS, or Linux)

```
python -m venv .venv
.venv\Scripts\activate            (Windows)   or   source .venv/bin/activate   (macOS/Linux)
pip install -r requirements.txt
pip install -e .
python -m pytest -q               (every test should pass)
```

## 2. Start the system

```
uvicorn agentic_scm.app.api:app --port 8000
```

- `http://localhost:8000/app` — the mobile app: one screen for every role, a live map, and "ask your agent" (on a phone on the same network, use the computer's IP address; the browser offers "Add to Home screen")
- `http://localhost:8000/dashboard` — operations dashboard (signs in as `admin`/`admin`)
- `http://localhost:8000/ussd` — USSD simulator (press **Dial**, then reply with menu numbers)
- `http://localhost:8000/docs` — interactive API documentation

Environment options: `ANTHROPIC_API_KEY` (or the `.env` file) enables the frontier model; `AGENTIC_SCM_CLAUDE_MODEL` selects the model (default `claude-sonnet-5-5`); `AGENTIC_SCM_LLM=0` forces the rules; `AGENTIC_SCM_SCENARIO=power` (or `connectivity`, `traffic`, `surge`) starts the live twin in a disruption scenario; `AGENTIC_SCM_AUTOPLAY=1` advances the clock automatically.

## 3. Demo accounts (prototype only; the password is the username)

| Role | Usernames | What the screen shows |
|---|---|---|
| Consumer | `consumer1` (Yaba), `consumer2` (Lekki Phase 1) | Best offer for each product, compare all offers, buy, my orders with price, driver and the agent's reason |
| Supplier company | `eko` (Eko Staples), `lagoon` (Lagoon Foods), `mainland` (Mainland Provisions) | Each hub's stock, days of cover, list price and the agent's price; sales; purchases from importers |
| Importer / manufacturer | `atlantic` (Apapa Port), `tincan` (Tin Can Island Port), `agbara` (Agbara manufacturer), `mile12` (Mile 12 produce) | Orders received by company, prices, lead time, network demand and stock |
| Fleet owner | `swiftride` (SwiftRide Logistics), `kobo` (Kobo Dispatch) | Every vehicle with driver, position, trips and earnings; switch a vehicle off duty |
| Driver | `tunde`, `chinedu`, `musa`, … (first name of any of the 27 drivers) | Current trip, money kept today and in total, recent trips, online switch |
| Shop | `retailer1` (Mile 12) | API only: inventory views, forecasts, reorders |
| Developer / administrator | `dev1`, `admin` | Every endpoint; the dashboard's clock and outage controls |

Every screen has **Map** (hubs in their company's colour, importers as black diamonds, market zones, and moving vehicles) and **Ask agent** (type in English or Pidgin, or tap a suggested question).

## 4. A short demonstration

1. **Consumer** (`consumer1`): on Home, each product shows the best offer the Consumer Agent can find. Tap **Compare** on rice to see all six offers, then **Buy**. The order shows which company and hub won, the price, and why.
2. **Ask agent** as the consumer: "Abeg bring two bag rice come Yaba". The agent places the order and answers in Pidgin.
3. **Supplier** (`eko`): the agent's prices are below list (▼) where stock is above plan and above list (▲) where it is short. Ask: "Which of my hubs go run out first?"
4. **Driver** (`tunde`): the wallet shows what Tunde has kept today after fuel. Open **Map** to see him on the road. Ask: "How much I don make today?"
5. **Fleet owner** (`swiftride`): switch a vehicle off duty; its driver stops winning routes.
6. **Dashboard**: choose **H1 Apapa Hub** and click **Take offline 60 min**, then **+30 min**; the Orchestrator moves waiting orders to other hubs.
7. **USSD**: dial, **1** (Buy), **1** (Rice), **2**, type **Yaba**; the menu shows the best price before you confirm.

## 5. Reproduce the experiments

```
python experiments/run_experiments.py --workers 2                 (900 runs, the main design)
python experiments/run_experiments.py --workers 2 --sensitivity   (congestion ±30%)
python experiments/run_experiments.py --workers 2 --repro         (reproduction check)
python experiments/robustness_checks.py --workers 2               (real data and one-at-a-time sensitivity)
python experiments/routing_eval.py ; python experiments/forecast_eval.py ; python experiments/api_bench.py
python experiments/llm_eval.py ; python experiments/llm_eval.py --noisy      (needs the API key)
python experiments/assistant_eval.py                                         (needs the API key)
python paper/v2/analysis_v2.py ; python paper/v2/figures_v2.py ; python paper/v2/build_v2.py
```

The results of the first version of the system (three hubs run by one operator, local Qwen models) are kept in `results/archive_v1/` and `configs/archive/`.
