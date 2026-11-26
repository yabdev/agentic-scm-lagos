"""Layer 4 model evaluation — demand forecaster on a public dataset (UCI Online Retail II).

Data: Chen, D. (2012). Online Retail II [dataset]. UCI Machine Learning Repository, DOI 10.24432/C5CG6D,
licence CC BY 4.0. A UK online retailer's transactions, 1 Dec 2009 – 9 Dec 2011. This is NOT Lagos data; it is
used only to test whether the forecasting model class beats simple baselines on real multi-item daily demand.

Protocol: daily units for the 50 products sold on the most days; cancellations, non-positive quantities/prices,
and non-product codes removed. Calendar days with no trading are kept as zero-demand days (the day-of-week
feature captures the closed Saturdays). Training: up to 2011-08-31. Test: every forecast origin from 2011-08-31 to
2011-12-08, horizons 1 and 3 days. Baselines: seasonal naive (same weekday last week) and 7-day moving average.
MASE is scaled by the in-sample mean absolute weekly-seasonal difference of each series.

Usage: python experiments/forecast_eval.py --xlsx path/to/online_retail_II.xlsx
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from agentic_scm.models.forecast import GlobalForecaster, moving_average, seasonal_naive  # noqa: E402

NON_PRODUCT = {"POST", "DOT", "M", "C2", "D", "S", "B", "AMAZONFEE", "BANK CHARGES", "CRUK", "PADS", "ADJUST",
               "ADJUST2", "TEST001", "TEST002"}


def load_series(xlsx: Path, n_items: int = 50) -> tuple[np.ndarray, pd.DatetimeIndex, list[str], dict]:
    cache = REPO / "data" / "processed" / "online_retail_daily.csv"
    meta = cache.with_suffix(".json")
    if cache.exists() and meta.exists():
        daily = pd.read_csv(cache, dtype={"StockCode": str}, parse_dates=["date"])
        daily.attrs["raw_rows"] = json.loads(meta.read_text())["raw_rows"]
    else:
        frames = pd.read_excel(xlsx, sheet_name=None, dtype={"StockCode": str, "Invoice": str})
        df = pd.concat(frames.values(), ignore_index=True)
        raw_rows = len(df)
        df = df[~df["Invoice"].astype(str).str.startswith("C") & (df["Quantity"] > 0) & (df["Price"] > 0)]
        df = df[~df["StockCode"].str.upper().isin(NON_PRODUCT)]
        df["date"] = pd.to_datetime(df["InvoiceDate"]).dt.normalize()
        daily = df.groupby(["StockCode", "date"])["Quantity"].sum().reset_index()
        daily.attrs["raw_rows"] = raw_rows
        cache.parent.mkdir(parents=True, exist_ok=True)
        daily.to_csv(cache, index=False)
        meta.write_text(json.dumps({"raw_rows": raw_rows, "source": str(xlsx.name)}))
    days = pd.date_range(daily["date"].min(), daily["date"].max(), freq="D")
    active = daily.groupby("StockCode")["date"].nunique().sort_values(ascending=False)
    items = list(active.index[:n_items])
    piv = daily[daily["StockCode"].isin(items)].pivot(index="StockCode", columns="date", values="Quantity")
    piv = piv.reindex(index=items, columns=days).fillna(0.0)
    info = {"products": len(active), "days": len(days), "selected_items": n_items,
            "min_active_days_selected": int(active.iloc[n_items - 1]), "start": str(days[0].date()),
            "end": str(days[-1].date())}
    return piv.to_numpy(), days, items, info


def evaluate(Y: np.ndarray, days: pd.DatetimeIndex, split: str = "2011-08-31") -> dict:
    dow = np.concatenate([days.dayofweek.to_numpy(), (days[-1].dayofweek + np.arange(1, 11)) % 7])
    event = np.zeros(len(dow), dtype=bool)
    train_end = int(np.where(days == pd.Timestamp(split))[0][0])
    fc = GlobalForecaster(horizons=(1, 2, 3), n_estimators=300, seed=0).fit(Y[:, :train_end + 1], dow, event)
    scale = np.array([np.mean(np.abs(Y[i, 7:train_end + 1] - Y[i, :train_end + 1 - 7])) for i in range(Y.shape[0])])
    res = {}
    for h in (1, 3):
        rows = {"lightgbm": [], "seasonal_naive": [], "moving_avg_7": [], "actual": [], "scale": []}
        for o in range(train_end, Y.shape[1] - h):
            P = fc.predict_many(Y[:, :o + 1], dow, event, o, list(range(Y.shape[0])), (h,))[:, 0]
            for i in range(Y.shape[0]):
                rows["lightgbm"].append(P[i])
                rows["seasonal_naive"].append(seasonal_naive(Y[i], o, h))
                rows["moving_avg_7"].append(moving_average(Y[i], o))
                rows["actual"].append(Y[i, o + h])
                rows["scale"].append(scale[i])
        act, sc = np.array(rows["actual"]), np.array(rows["scale"])
        res[f"h{h}"] = {}
        for name in ("lightgbm", "seasonal_naive", "moving_avg_7"):
            pred = np.array(rows[name])
            err = np.abs(act - pred)
            res[f"h{h}"][name] = {"MAE": float(err.mean()), "RMSE": float(np.sqrt(np.mean((act - pred) ** 2))),
                                  "WAPE": float(err.sum() / act.sum()), "MASE": float(np.mean(err / np.maximum(sc, 1e-9))),
                                  "n": int(len(act))}
    res["train_days"] = train_end + 1
    res["test_origins"] = Y.shape[1] - 1 - train_end
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--xlsx", default=str(REPO / "data" / "raw" / "online_retail_II.xlsx"))
    ap.add_argument("--out", default=str(REPO / "results" / "forecast"))
    a = ap.parse_args()
    Y, days, items, info = load_series(Path(a.xlsx))
    res = evaluate(Y, days)
    res["data"] = info
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "forecast_eval.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    for h in ("h1", "h3"):
        for k, v in res[h].items():
            print(h, f"{k:15}", {m: round(x, 3) for m, x in v.items()})


if __name__ == "__main__":
    main()
