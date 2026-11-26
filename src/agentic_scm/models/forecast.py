"""Layer 4 — Demand forecasting.

A global gradient-boosted model (LightGBM, Poisson objective) over many demand series, using calendar features
(day of week, a calendar event flag), lagged demand, and rolling means at the forecast origin. Horizons up to
seven days are produced directly from features that are observed at the origin, so no recursive prediction is
needed. A seasonal-naive and a moving-average forecaster are provided as baselines.

The same model class is evaluated on the public UCI Online Retail II dataset (experiments/forecast_eval.py) and
used by the Inventory Agent inside the twin.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import lightgbm as lgb
import numpy as np

FEATURES = ["dow", "event", "lag7", "lag14", "mean7", "mean28", "series_mean", "series_id", "h"]
MIN_HISTORY = 28


def _rows(y: np.ndarray, dow: np.ndarray, event: np.ndarray, sid: int, smean: float, origins, horizons):
    """Feature rows for one series. ``y`` is the observed history (index = day)."""
    X, T = [], []
    for o in origins:
        if o < MIN_HISTORY - 1:
            continue
        m7 = y[o - 6:o + 1].mean()
        m28 = y[o - 27:o + 1].mean()
        for h in horizons:
            t = o + h
            X.append([dow[t], float(event[t]), y[t - 7], y[t - 14], m7, m28, smean, sid, h])
            T.append(y[t] if t < len(y) else np.nan)
    return X, T


@dataclass
class GlobalForecaster:
    horizons: tuple[int, ...] = (1, 2, 3)
    n_estimators: int = 200
    learning_rate: float = 0.05
    num_leaves: int = 15
    seed: int = 0
    model: lgb.LGBMRegressor | None = None
    sigma: dict[int, float] = field(default_factory=dict)  # per-series one-step error (holdout)

    def _train_matrix(self, Y: np.ndarray, dow: np.ndarray, event: np.ndarray, upto: int):
        X, T = [], []
        for sid in range(Y.shape[0]):
            y = Y[sid, :upto]
            smean = float(y.mean())
            xs, ts = _rows(y, dow, event, sid, smean, range(MIN_HISTORY - 1, upto - 1), self.horizons)
            keep = [i for i, t in enumerate(ts) if not np.isnan(t)]
            X += [xs[i] for i in keep]
            T += [ts[i] for i in keep]
        return np.asarray(X, dtype=float), np.asarray(T, dtype=float)

    def _new_model(self) -> lgb.LGBMRegressor:
        return lgb.LGBMRegressor(objective="poisson", n_estimators=self.n_estimators,
                                 learning_rate=self.learning_rate, num_leaves=self.num_leaves,
                                 min_child_samples=10, subsample=0.9, subsample_freq=1, colsample_bytree=0.9,
                                 random_state=self.seed, verbose=-1, n_jobs=1)

    def fit(self, Y: np.ndarray, dow: np.ndarray, event: np.ndarray, holdout: int = 14) -> "GlobalForecaster":
        """Fit on series matrix ``Y`` (series x days). Error scale is estimated on the last ``holdout`` days."""
        n_days = Y.shape[1]
        if holdout and n_days - holdout > MIN_HISTORY + 7:
            m = self._new_model()
            X, T = self._train_matrix(Y, dow, event, n_days - holdout)
            m.fit(X, T)
            HX, HT, owner = [], [], []
            for sid in range(Y.shape[0]):
                xs, ts = _rows(Y[sid], dow, event, sid, float(Y[sid, :n_days - holdout].mean()),
                               range(n_days - holdout - 1, n_days - 1), (1,))
                HX += xs
                HT += ts
                owner += [sid] * len(xs)
            err = np.asarray(HT) - m.predict(np.asarray(HX, dtype=float))
            owner = np.asarray(owner)
            for sid in range(Y.shape[0]):
                self.sigma[sid] = float(np.sqrt(np.mean(np.square(err[owner == sid]))))
        X, T = self._train_matrix(Y, dow, event, n_days)
        self.model = self._new_model()
        self.model.fit(X, T)
        return self

    def features_at(self, Y: np.ndarray, dow: np.ndarray, event: np.ndarray, origin: int, sid: int,
                    horizons=None) -> np.ndarray:
        y = Y[sid, :origin + 1]
        xs, _ = _rows(np.concatenate([y, np.zeros(8)]), dow, event, sid, float(y.mean()), [origin],
                      horizons or self.horizons)
        return np.asarray(xs, dtype=float)

    def predict(self, Y: np.ndarray, dow: np.ndarray, event: np.ndarray, origin: int, sid: int,
                horizons=None) -> np.ndarray:
        X = self.features_at(Y, dow, event, origin, sid, horizons)
        return np.clip(self.model.predict(X), 0, None)

    def predict_many(self, Y: np.ndarray, dow: np.ndarray, event: np.ndarray, origin: int, sids,
                     horizons=None) -> np.ndarray:
        """Forecasts for many series at once: returns array (len(sids), len(horizons))."""
        hz = tuple(horizons or self.horizons)
        X = np.vstack([self.features_at(Y, dow, event, origin, sid, hz) for sid in sids])
        return np.clip(self.model.predict(X), 0, None).reshape(len(sids), len(hz))

    def explain(self, Y: np.ndarray, dow: np.ndarray, event: np.ndarray, origin: int, sid: int, h: int = 1):
        """SHAP-style feature contributions (LightGBM TreeSHAP) for one forecast, on the log-rate scale."""
        X = self.features_at(Y, dow, event, origin, sid, (h,))
        contrib = self.model.predict(X, pred_contrib=True)[0]
        parts = dict(zip(FEATURES, contrib[:-1]))
        return {"bias": float(contrib[-1]), "contributions": {k: float(v) for k, v in parts.items()},
                "features": dict(zip(FEATURES, X[0].tolist()))}


def seasonal_naive(y: np.ndarray, origin: int, h: int, season: int = 7) -> float:
    t = origin + h
    return float(y[t - season * ((h - 1) // season + 1)])


def moving_average(y: np.ndarray, origin: int, window: int = 7) -> float:
    return float(y[origin - window + 1:origin + 1].mean())


def metrics(actual: np.ndarray, pred: np.ndarray, insample_scale: float) -> dict[str, float]:
    err = actual - pred
    mae = float(np.mean(np.abs(err)))
    return {"MAE": mae, "RMSE": float(np.sqrt(np.mean(err ** 2))),
            "WAPE": float(np.sum(np.abs(err)) / max(np.sum(np.abs(actual)), 1e-9)),
            "MASE": mae / insample_scale if insample_scale > 0 else float("nan")}
