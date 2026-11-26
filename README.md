# Agentic supply chain for smart cities: a Lagos marketplace proof of concept

Code, configuration, tests, experiment scripts and per-run results of Jude Kelechi Ibeh's Master of Information Technology project at the University of Lagos (supervisor: Dr E. P. Fasina).

The system is an agentic supply-chain marketplace for Lagos. Consumers, three competing supplier companies, importers and manufacturers, fleet owners and drivers each act through their own software agent and screen, and an Orchestrator coordinates them through offer, quote and route-bidding rounds. Forecasting, routing and pricing decisions are made by models and carried out by deterministic code; a frontier language model only reads English and Nigerian Pidgin messages, answers each role's questions and passes users' own requests to their agents, with a rules fallback when it is unavailable.

The marketplace runs on a SimPy discrete-event model of six hubs, 27 vehicles and 20 market zones placed on OpenStreetMap coordinates with OSRM road times. It is evaluated against a non-agentic baseline and four ablations under normal operation, hub power outages, connectivity loss, slow lagoon crossings and a demand surge, with 30 common-random-number replications per cell, and checked against real outage durations and real retail sales records.

This is a research prototype evaluated in simulation. It is not a deployed logistics service, and the results compare policies; they are not measured savings for Lagos firms.

## Repository layout

| Path | Contents |
| --- | --- |
| `src/agentic_scm/` | The implementation, one sub-package per layer of the eight-layer architecture: `physical` (SimPy twin), `network` (event bus, store-and-forward), `data` (knowledge graph, retrieval), `models` (forecaster, router, language), `paradigm` (explanations, fallbacks), `services`, `agents`, `policies` (baseline) and `app` (API, mobile web app, USSD, dashboard) |
| `configs/twin_lagos.yaml` | Every model value, each with its public source or an `assumption` label; the first version is in `configs/archive/` |
| `experiments/` | Main experiments, robustness and sensitivity checks, component evaluations and diagnostics |
| `tests/` | Automated tests |
| `data/` | Constructed language test sets (written for this project), processed public demand data and network sources |
| `results/` | Raw per-run results and logs. Superseded runs are kept, with a README explaining why: `results/archive_v1/`, `results/experiments/superseded_2026-10-22_ties/` and `results/experiments/superseded_2026-11-04_capacity/` |
| `paper/v2/analysis_v2.py`, `paper/v2/figures_v2.py`, `paper/make_figures.py` | Regenerate the statistics (`paper/v2/numbers.json`) and figures (`paper/figures/`) from the per-run results |
| `docs/USER_GUIDE.md` | Installation, use and demo accounts |
| `docs/pidgin_review/` | Protocol and pack for an independent review of the Nigerian Pidgin test messages |
| `tools/make_release.py` | Builds the release archive |

The thesis and the journal manuscript are not in this repository.

## Quick start

```
python -m venv .venv
source .venv/bin/activate          (Windows: .venv\Scripts\activate)
pip install -r requirements.txt
pip install -e .
python -m pytest -q
uvicorn agentic_scm.app.api:app --port 8000
```

Then open `http://localhost:8000/dashboard` for the operations dashboard and `http://localhost:8000/app` for the role screens. On Windows, `run_demo.bat` sets everything up and starts the demo. The demo accounts are listed in `docs/USER_GUIDE.md`.

The language model is optional. To use it, put a file named `.env` in the project folder containing `ANTHROPIC_API_KEY=...`. Never commit that file; `.gitignore` excludes it. Without a key, every screen runs on the rules fallback.

## Reproducing the results

```
python experiments/run_experiments.py --workers 2      (main comparison: 900 runs)
python experiments/robustness_checks.py --workers 2    (real outage durations, real demand records, sensitivity)
python experiments/robustness_significance.py          (paired significance of every robustness comparison)
python paper/v2/analysis_v2.py                         (statistics and tables)
python paper/v2/figures_v2.py                          (figures)
```

All random streams are seeded and separated by purpose, so the same seeds give the same results; a separate batch re-ran 150 runs and every pair matched exactly.

## Known limitations

- The demo accounts and the default token secret are for local use only. Set `AGENTIC_SCM_SECRET` to your own value before exposing the API on a network.
- Order tracking and cancellation do not yet check that the caller placed the order, and the role assistants carry out a user's own requests (such as placing an order) without a separate confirmation step. The platform is not ready for real customers.
- Messages sent to the frontier model leave the platform for a third-party processor. Use with real people would need consent and a data-processing agreement under the Nigeria Data Protection Act 2023, or a model hosted under the operator's control.

## Licence and citation

The code is released under the MIT licence (`LICENSE`). The data and results produced by this project are released under CC BY 4.0. Third-party data keep their own licences: UCI Online Retail II (CC BY 4.0) and OpenStreetMap (ODbL). To cite this work, use `CITATION.cff`.
