"""Generate every figure in the thesis from configuration and result files.

Usage: python paper/make_figures.py            (writes paper/figures/*.png)
Colours: categorical slots from the validated reference palette (blue, orange, aqua, yellow, magenta),
assigned in fixed order to policies; text stays in neutral ink.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
FIG = REPO / "paper" / "figures"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e2dc"
SLOT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
POLICY_COLOR = {"A1": SLOT[0], "B0": SLOT[1], "A1-noForecast": SLOT[2], "A1-noCoord": SLOT[3], "A1-noSF": SLOT[4]}
POLICY_LABEL = {"B0": "B0 baseline", "A1": "A1 agentic", "A1-noForecast": "A1 without forecasting",
                "A1-noCoord": "A1 without coordination", "A1-noSF": "A1 without store-and-forward"}
SCENARIOS = ["normal", "power", "connectivity", "traffic", "surge"]

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight"})


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / name, facecolor="white")
    plt.close(fig)


# ------------------------------------------------------------------ Chapter 3
def workflow():
    steps = ["0  Scope and\ncharter", "1  Literature and\nevidence audit", "2  Parameters, data,\nand scenarios",
             "3  Twin, event bus,\ndata, baseline", "4  Models and\nAI paradigms", "5  Agents, services,\nand channels",
             "6  Frozen\nexperiments", "7  Thesis", "8  QA and\ndefence"]
    fig, ax = plt.subplots(figsize=(9, 3.0))
    ax.axis("off")
    w, h, gap = 1.62, 0.8, 0.26
    pos = [(i * (w + gap), 1.3) for i in range(5)] + [(i * (w + gap), 0.0) for i in range(4)]
    for i, (s_, (x, y)) in enumerate(zip(steps, pos)):
        hot = i == 6
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                    fc="#fdf0e9" if hot else "#eef4fb", ec=SLOT[1] if hot else SLOT[0], lw=1))
        ax.text(x + w / 2, y + h / 2, s_, ha="center", va="center", fontsize=8, color=INK)
    for i in range(len(steps) - 1):
        (x0, y0), (x1, y1) = pos[i], pos[i + 1]
        if y0 == y1:
            ax.annotate("", xy=(x1, y1 + h / 2), xytext=(x0 + w, y0 + h / 2), arrowprops=dict(arrowstyle="->", color=MUTED))
        else:  # wrap from the end of the first row to the start of the second, through the gap between rows
            ymid = (y0 + y1 + h) / 2
            ax.plot([x0 + w / 2, x0 + w / 2, x1 + w / 2], [y0, ymid, ymid], color=MUTED, lw=1)
            ax.annotate("", xy=(x1 + w / 2, y1 + h + 0.02), xytext=(x1 + w / 2, ymid),
                        arrowprops=dict(arrowstyle="->", color=MUTED))
    ax.text(0, -0.35, "Each stage ends with a written record; development seeds 1-3 are kept apart from the reported seeds 101-130.",
            fontsize=8, color=MUTED)
    ax.set_xlim(-0.05, 5 * (w + gap))
    ax.set_ylim(-0.5, 2.2)
    save(fig, "figure_3_1_workflow.png")


def architecture():
    layers = [
        ("8  Application", "REST API + JWT roles  |  role screens: consumer, supplier, importer, fleet owner, driver\n"
                           "\"ask your agent\" on every screen  |  live map  |  USSD  |  operations dashboard"),
        ("7  Agentic", "Orchestrator (offers, quotes, route awards, reallocation)  |  Consumer, Supplier (x3),\n"
                       "Importer/manufacturer (x4), Inventory, Fleet and Driver (x27) agents  (memory, events)"),
        ("6  Service", "cognitive  |  XAI  |  AI/ML & simulation  |  data  |  connection services"),
        ("5  AI design paradigm", "XAI (TreeSHAP, decision reasons)  |  edge AI on CPU  |  Resilient AI (rules when offline)"),
        ("4  Model", "LightGBM forecaster  |  OR-Tools router  |  live ETA  |  frontier LLM (Claude) + rules"),
        ("3  Data ingestion", "SQLite store  |  knowledge graph (companies, hubs, importers, fleets)  |  retrieval index"),
        ("2  Cloud integration & network", "event bus  |  store-and-forward outboxes  |  idempotent replay"),
        ("1  Physical (simulated)", "SimPy twin: 3 supplier companies x 2 hubs, 4 importers and makers, 20 markets, 27 vehicles,\n"
                                    "prices, fees, demand, orders, outages, traffic"),
    ]
    fig, ax = plt.subplots(figsize=(10, 5.2))
    ax.axis("off")
    for i, (name, comp) in enumerate(layers):
        y = (len(layers) - 1 - i) * 1.0
        fc = "#fdf6e3" if i == 0 else ("#e9f1fb" if i >= 6 else "#f4f4f2")
        ax.add_patch(FancyBboxPatch((0, y), 13, 0.82, boxstyle="round,pad=0.02,rounding_size=0.1", fc=fc, ec=MUTED, lw=0.8))
        ax.text(0.2, y + 0.41, name, va="center", fontsize=9, fontweight="bold", color=INK)
        ax.text(4.4, y + 0.41, comp, va="center", fontsize=7.6, color=INK, linespacing=1.25)
    ax.set_xlim(-0.1, 13.1)
    ax.set_ylim(-0.1, len(layers))
    save(fig, "figure_3_1_architecture_v2.png")


def network():
    from agentic_scm.config import load_config
    cfg = load_config()
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    for nid in cfg.ids:
        n = cfg.nodes[nid]
        if n.kind == "hub":
            ax.scatter(n.lon, n.lat, marker="s", s=90, color=SLOT[1], edgecolor="white", linewidth=1.5, zorder=3)
        else:
            ax.scatter(n.lon, n.lat, marker="^" if n.island else "o", s=30 + 25 * n.weight,
                       color=SLOT[0] if not n.island else SLOT[2], edgecolor="white", linewidth=1, zorder=3)
        off = {"R07": (-62, 6), "R10": (6, 4), "R20": (4, -10), "R12": (-40, 6), "R06": (6, -9), "R05": (-20, 7)}.get(nid, (4, 3))
        ax.annotate(n.name.replace(" (Balogun area)", "").replace(" (Tejuosho area)", ""), (n.lon, n.lat), xytext=off,
                    textcoords="offset points", fontsize=6.8, color=INK)
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], marker="s", ls="", color=SLOT[1], label="Hub (mainland)"),
                       Line2D([], [], marker="o", ls="", color=SLOT[0], label="Retail zone (mainland)"),
                       Line2D([], [], marker="^", ls="", color=SLOT[2], label="Retail zone across the lagoon")],
              loc="lower left", fontsize=7.5)
    ax.set_aspect("equal", adjustable="datalim")
    save(fig, "figure_3_3_network.png")


# ------------------------------------------------------------------ Chapter 4
def load_runs():
    path = REPO / "results" / "experiments" / "runs.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def ci(xs):
    xs = np.asarray(xs, float)
    if len(xs) < 2:
        return float(xs.mean()), 0.0
    from scipy import stats
    return float(xs.mean()), float(stats.t.ppf(0.975, len(xs) - 1) * xs.std(ddof=1) / np.sqrt(len(xs)))


def main_bars(runs):
    metrics = [("on_time_rate", "On-time delivery rate (%)", 100), ("fill_rate", "Walk-in fill rate (%)", 100),
               ("vehicle_km", "Vehicle-km over 18 days (thousand)", 1e-3), ("cost_per_day_ngn", "Cost index (₦ million/day)", 1e-6)]
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.2))
    for ax, (m, label, k) in zip(axes.ravel(), metrics):
        x = np.arange(len(SCENARIOS))
        for j, p in enumerate(["B0", "A1"]):
            vals = [ci([r[m] * k for r in runs if r["policy"] == p and r["scenario"] == s]) for s in SCENARIOS]
            ax.bar(x + (j - 0.5) * 0.38, [v[0] for v in vals], 0.36, yerr=[v[1] for v in vals], color=POLICY_COLOR[p],
                   label=POLICY_LABEL[p], error_kw=dict(ecolor=INK, lw=0.8, capsize=2))
        ax.set_xticks(x, SCENARIOS)
        ax.set_title(label, fontsize=9, loc="left", color=INK)
        if m == "fill_rate":
            lo = min(np.mean([r[m] for r in runs if r["scenario"] == s and r["policy"] in ("B0", "A1")]) for s in SCENARIOS)
            ax.set_ylim(max(0, 100 * lo - 3), 100.5)
        if m == "on_time_rate":
            ax.set_ylim(0, 105)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.legend(h, l, loc="lower center", ncol=2, fontsize=8.5, bbox_to_anchor=(0.5, 0.0))
    save(fig, "figure_4_4_main_comparison.png")


def daily_series(runs):
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.1))
    for ax, (sc, metric, title) in zip(axes, [("traffic", "on_time", "Traffic: daily on-time rate (%)"),
                                             ("power", "on_time", "Power: daily on-time rate (%)"),
                                             ("surge", "lost", "Surge: daily lost walk-in units")]):
        for p in ["B0", "A1"]:
            rs = [r for r in runs if r["policy"] == p and r["scenario"] == sc]
            if not rs:
                continue
            days = len(rs[0]["daily"])
            M = []
            for r in rs:
                d = r["daily"]
                if metric == "on_time":
                    M.append([100 * x["orders_on_time"] / x["orders_due"] if x["orders_due"] else np.nan for x in d])
                else:
                    lost = [x["lost_units"] for x in d]
                    M.append(np.diff([0] + lost))
            M = np.array(M, float)
            xs = np.arange(days)
            ax.plot(xs[3:], np.nanmean(M, axis=0)[3:], color=POLICY_COLOR[p], lw=2, label=POLICY_LABEL[p], marker="o", ms=3)
        win = {"traffic": (8, 14), "surge": (10, 12)}.get(sc)
        if win:
            ax.axvspan(win[0] - 0.5, win[1] + 0.5, color=GRID, alpha=0.6, lw=0)
        ax.set_title(title, fontsize=9, loc="left")
        ax.set_xlabel("Simulated day")
    axes[0].legend(fontsize=7.5, loc="lower left")
    fig.tight_layout()
    save(fig, "figure_4_5_daily_resilience.png")


def ablation(runs):
    pols = ["A1", "A1-noForecast", "A1-noCoord", "A1-noSF", "B0"]
    metrics = [("on_time_rate", "On-time rate (%)", 100), ("lost_units", "Lost walk-in units", 1),
               ("vehicle_km", "Vehicle-km (thousand)", 1e-3)]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.3))
    x = np.arange(len(SCENARIOS))
    for ax, (m, label, k) in zip(axes, metrics):
        for j, p in enumerate(pols):
            vals = [ci([r[m] * k for r in runs if r["policy"] == p and r["scenario"] == s]) for s in SCENARIOS]
            ax.bar(x + (j - 2) * 0.16, [v[0] for v in vals], 0.15, yerr=[v[1] for v in vals], color=POLICY_COLOR[p],
                   label=POLICY_LABEL[p], error_kw=dict(ecolor=INK, lw=0.6, capsize=1.5))
        ax.set_xticks(x, SCENARIOS, fontsize=7.5)
        ax.set_title(label, fontsize=9, loc="left")
    h, l = axes[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.legend(h, l, loc="lower center", ncol=5, fontsize=8, bbox_to_anchor=(0.5, 0.0))
    save(fig, "figure_4_6_ablations.png")


def slm_chart():
    path = REPO / "results" / "slm" / "slm_results.json"
    if not path.exists():
        return
    res = json.loads(path.read_text())
    names = [k for k in res if not k.startswith("_")]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.0))
    x = np.arange(len(names))
    axes[0].bar(x - 0.2, [100 * res[n]["intent_acc"] for n in names], 0.38, color=SLOT[0], label="Intent accuracy")
    axes[0].bar(x + 0.2, [100 * res[n]["exact_match"] for n in names], 0.38, color=SLOT[1], label="All fields correct")
    axes[0].set_xticks(x, names, fontsize=7.5)
    axes[0].set_ylim(0, 125)
    axes[0].set_yticks([0, 20, 40, 60, 80, 100])
    axes[0].set_title("Accuracy on 137 held-out messages (%)", fontsize=9, loc="left")
    axes[0].legend(fontsize=7.5, loc="upper center", ncol=2)
    axes[1].bar(x, [res[n]["p95_ms"] / 1000 for n in names], 0.5, color=SLOT[2])
    axes[1].set_xticks(x, names, fontsize=7.5)
    axes[1].set_yscale("symlog", linthresh=0.01)
    axes[1].set_title("95th-percentile latency per message (s, log scale)", fontsize=9, loc="left")
    axes[1].set_ylim(0, max(res[n]["p95_ms"] for n in names) / 1000 * 4)
    for i, n in enumerate(names):
        v = res[n]["p95_ms"]
        lab = f"{v / 1000:.1f} s" if v >= 1000 else f"{v:.1f} ms"
        axes[1].text(i, v / 1000 * 1.15 + 0.002, lab, ha="center", fontsize=7, color=INK)
    fig.tight_layout()
    save(fig, "figure_4_3_language.png")


def forecast_chart():
    path = REPO / "results" / "forecast" / "forecast_eval.json"
    if not path.exists():
        return
    res = json.loads(path.read_text())
    models = ["lightgbm", "seasonal_naive", "moving_avg_7"]
    labels = {"lightgbm": "LightGBM global", "seasonal_naive": "Seasonal naive", "moving_avg_7": "7-day moving average"}
    fig, ax = plt.subplots(figsize=(6.4, 2.8))
    x = np.arange(2)
    for j, m in enumerate(models):
        vals = [res[h][m]["MASE"] for h in ("h1", "h3")]
        bars = ax.bar(x + (j - 1) * 0.26, vals, 0.24, color=SLOT[j], label=labels[m])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=7, color=INK)
    ax.set_xticks(x, ["1 day ahead", "3 days ahead"])
    ax.set_ylim(0, 1.1)
    ax.set_title("Forecast error on UCI Online Retail II (MASE, lower is better)", fontsize=9, loc="left")
    ax.legend(fontsize=7.5, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    save(fig, "figure_4_2_forecast.png")


def channels():
    from PIL import Image
    a, b = FIG / "figure_4_8_ussd.png", FIG / "figure_4_9_mobile.png"
    if not (a.exists() and b.exists()):
        return
    ia, ib = Image.open(a).convert("RGB"), Image.open(b).convert("RGB")
    h = max(ia.height, ib.height)
    canvas = Image.new("RGB", (ia.width + ib.width + 60, h), "white")
    canvas.paste(ia, (0, 0))
    canvas.paste(ib, (ia.width + 60, 0))
    canvas.save(FIG / "figure_4_8_channels.png")


def main():
    channels()
    workflow()
    architecture()
    network()
    runs = load_runs()
    forecast_chart()
    slm_chart()
    if runs:
        main_bars(runs)
        daily_series(runs)
        ablation(runs)
    print("figures written to", FIG)


if __name__ == "__main__":
    main()
