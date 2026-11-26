"""Chapter Four result figures for the v2 marketplace design (paper/figures/figure_4_*_v2.png)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "paper"))
from make_figures import GRID, INK, SLOT, ci, save  # noqa: E402

SCEN = ["normal", "power", "connectivity", "traffic", "surge"]
COL = {"A1": SLOT[0], "B0": SLOT[1], "A1-noPrice": "#7c4dbd", "A1-noForecast": SLOT[2], "A1-noCoord": SLOT[3],
       "A1-noSF": SLOT[4]}
LAB = {"B0": "B0 conventional platform", "A1": "A1 agentic marketplace", "A1-noPrice": "A1 without price optimisation",
       "A1-noForecast": "A1 without forecasting", "A1-noCoord": "A1 without coordination",
       "A1-noSF": "A1 without store-and-forward"}


def runs(path=None):
    p = Path(path) if path else REPO / "results" / "experiments" / "runs.jsonl"
    return [json.loads(l) for l in p.read_text().splitlines()]


def bars(ax, R, pols, m, k, width, dots=False):
    """Bars from zero; or, when the axis cannot start at zero, points with error bars (so no bar is truncated)."""
    x = np.arange(len(SCEN))
    n = len(pols)
    for j, p in enumerate(pols):
        vals = [ci([r[m] * k for r in R if r["policy"] == p and r["scenario"] == s]) for s in SCEN]
        if dots:
            ax.errorbar(x + (j - (n - 1) / 2) * width, [v[0] for v in vals], yerr=[v[1] for v in vals], fmt="o", ms=4,
                        color=COL[p], label=LAB[p], ecolor=INK, elinewidth=0.6, capsize=1.5)
        else:
            ax.bar(x + (j - (n - 1) / 2) * width, [v[0] for v in vals], width * 0.95, yerr=[v[1] for v in vals],
                   color=COL[p], label=LAB[p], error_kw=dict(ecolor=INK, lw=0.6, capsize=1.5))
    ax.set_xticks(x, SCEN, fontsize=7.5)


def main_fig(R):
    metrics = [("on_time_rate", "On-time delivery rate (%)", 100), ("fill_rate", "Walk-in fill rate (%)", 100),
               ("vehicle_km", "Vehicle-km over 18 days (thousand)", 1e-3),
               ("consumer_paid_mean_ngn", "Paid per order, goods + delivery (₦ thousand)", 1e-3)]
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.2))
    for ax, (m, label, k) in zip(axes.ravel(), metrics):
        dots = m in ("fill_rate", "consumer_paid_mean_ngn")
        bars(ax, R, ["B0", "A1"], m, k, 0.38 if not dots else 0.2, dots=dots)
        ax.set_title(label + ("\n(axis does not start at zero)" if dots else ""), fontsize=9, loc="left", color=INK)
        vals = [r[m] * k for r in R if r["policy"] in ("B0", "A1")]
        if m in ("fill_rate",):
            ax.set_ylim(max(0, min(vals) - 0.5), 100.05)
        if m == "on_time_rate":
            ax.set_ylim(0, 105)
        if m == "consumer_paid_mean_ngn":
            ax.set_ylim(min(vals) * 0.9, max(vals) * 1.03)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.legend(h, l, loc="lower center", ncol=2, fontsize=8.5, bbox_to_anchor=(0.5, 0.0))
    save(fig, "figure_4_3_main_v2.png")


def daily_fig(R):
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.1))
    for ax, (sc, metric, title) in zip(axes, [("traffic", "on_time", "Traffic: daily on-time rate (%)"),
                                             ("power", "on_time", "Power: daily on-time rate (%)"),
                                             ("surge", "lost", "Surge: daily lost walk-in units")]):
        for p in ["B0", "A1"]:
            rs = [r for r in R if r["policy"] == p and r["scenario"] == sc]
            M = []
            for r in rs:
                d = r["daily"]
                if metric == "on_time":
                    M.append([100 * x["orders_on_time"] / x["orders_due"] if x["orders_due"] else np.nan for x in d])
                else:
                    M.append(np.diff([0] + [x["lost_units"] for x in d]))
            M = np.array(M, float)
            xs = np.arange(M.shape[1])
            ax.plot(xs[3:], np.nanmean(M, axis=0)[3:], color=COL[p], lw=2, label=LAB[p], marker="o", ms=3)
        win = {"traffic": (8, 14), "surge": (10, 12)}.get(sc)
        if win:
            ax.axvspan(win[0] - 0.5, win[1] + 0.5, color=GRID, alpha=0.6, lw=0)
        ax.set_title(title, fontsize=9, loc="left")
        ax.set_xlabel("Simulated day")
    axes[0].legend(fontsize=7.5, loc="lower left")
    fig.tight_layout()
    save(fig, "figure_4_4_daily_v2.png")


def ablation_fig(R):
    pols = ["A1", "A1-noPrice", "A1-noForecast", "A1-noCoord", "A1-noSF", "B0"]
    metrics = [("on_time_rate", "On-time rate (%)", 100), ("lost_units", "Lost walk-in units", 1),
               ("vehicle_km", "Vehicle-km (thousand)", 1e-3), ("consumer_paid_mean_ngn", "Paid per order (₦ thousand)", 1e-3)]
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.2))
    for ax, (m, label, k) in zip(axes.ravel(), metrics):
        dots = m == "consumer_paid_mean_ngn"
        bars(ax, R, pols, m, k, 0.14, dots=dots)
        ax.set_title(label + ("\n(axis does not start at zero)" if dots else ""), fontsize=9, loc="left")
        if m == "consumer_paid_mean_ngn":
            vals = [r[m] * k for r in R]
            ax.set_ylim(min(vals) * 0.92, max(vals) * 1.03)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=8, bbox_to_anchor=(0.5, 0.0))
    save(fig, "figure_4_5_ablations_v2.png")


def market_fig(R):
    """Who gains in the normal scenario: consumers, supplier companies, drivers (B0, A1-noPrice, A1)."""
    pols = ["B0", "A1-noPrice", "A1"]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.2))
    spec = [("goods_price_index", "Goods price index", 1),
            ("supplier_gross_margin_ngn", "Suppliers' gross margin, 18 days (₦ million)", 1e-6),
            ("driver_margin_per_day_mean", "Driver's margin per day (₦ thousand)", 1e-3)]
    for ax, (m, label, k) in zip(axes, spec):
        vals = [ci([r[m] * k for r in R if r["policy"] == p and r["scenario"] == "normal"]) for p in pols]
        if m == "goods_price_index":
            for i, (v, p) in enumerate(zip(vals, pols)):
                ax.errorbar(i, v[0], yerr=v[1], fmt="o", ms=6, color=COL[p], ecolor=INK, elinewidth=0.6, capsize=2)
            label = "Goods price index (1 = average list price)\n(axis does not start at zero)"
        else:
            ax.bar(range(3), [v[0] for v in vals], 0.6, yerr=[v[1] for v in vals], color=[COL[p] for p in pols],
                   error_kw=dict(ecolor=INK, lw=0.6, capsize=2))
        ax.set_xticks(range(3), ["B0", "A1 without\nprice opt.", "A1"], fontsize=8)
        ax.set_title(label, fontsize=8.5, loc="left")
        lo = min(v[0] for v in vals)
        if m == "goods_price_index":
            ax.set_ylim(lo - 0.03, max(v[0] for v in vals) + 0.03)
        else:
            ax.set_ylim(0, max(v[0] for v in vals) * 1.08)
    # spread of drivers' daily margins (A1 vs B0), as points
    fig.tight_layout()
    save(fig, "figure_4_6_market_v2.png")


if __name__ == "__main__":
    R = runs(sys.argv[1] if len(sys.argv) > 1 else None)
    main_fig(R)
    daily_fig(R)
    ablation_fig(R)
    market_fig(R)
    print("figures written")
