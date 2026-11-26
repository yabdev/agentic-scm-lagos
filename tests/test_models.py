import numpy as np

from agentic_scm.models.forecast import GlobalForecaster, metrics, seasonal_naive
from agentic_scm.models.routing import Stop, VehicleSpec, direct_trips, greedy_routes, solve_vrp


def synthetic(n_series=6, days=84, seed=0):
    rng = np.random.default_rng(seed)
    dow = np.arange(days + 10) % 7
    event = np.zeros(days + 10, dtype=bool)
    event[40:43] = True
    wk = np.array([1, .9, 1, 1, 1.2, 1.4, .5])
    lam = 10 * wk[dow[:days]] * np.where(event[:days], 1.8, 1.0)
    Y = rng.poisson(lam, size=(n_series, days)).astype(float)
    return Y, dow, event


def test_forecaster_beats_seasonal_naive_on_weekly_pattern():
    Y, dow, event = synthetic()
    train = 70
    fc = GlobalForecaster(seed=0).fit(Y[:, :train], dow, event)
    preds, naive, act = [], [], []
    for o in range(train - 1, Y.shape[1] - 1):
        for sid in range(Y.shape[0]):
            preds.append(fc.predict(Y[:, :o + 1], dow, event, o, sid, (1,))[0])
            naive.append(seasonal_naive(Y[sid], o, 1))
            act.append(Y[sid, o + 1])
    scale = np.mean(np.abs(np.diff(Y[:, :train], axis=1)))
    m_fc, m_nv = metrics(np.array(act), np.array(preds), scale), metrics(np.array(act), np.array(naive), scale)
    assert m_fc["MAE"] < m_nv["MAE"]


def test_forecaster_explanations_sum_to_prediction():
    Y, dow, event = synthetic()
    fc = GlobalForecaster(seed=0).fit(Y, dow, event)
    ex = fc.explain(Y, dow, event, Y.shape[1] - 1, 0)
    log_rate = ex["bias"] + sum(ex["contributions"].values())
    pred = fc.predict(Y, dow, event, Y.shape[1] - 1, 0, (1,))[0]
    assert abs(np.exp(log_rate) - pred) < 1e-6 * max(pred, 1)


NODES = ["D", "A", "B", "C", "E"]
POS = {"D": 0, "A": 10, "B": 12, "C": 30, "E": 31}


def tfn(a, b, vt):
    return abs(POS[a] - POS[b]) * (0.5 if vt == "motorcycle" else 1.0)


def test_vrp_respects_capacity_and_serves_all_feasible_stops():
    stops = [Stop("A", 4), Stop("B", 4), Stop("C", 4), Stop("E", 4)]
    vehicles = [VehicleSpec("v1", 8, "van"), VehicleSpec("v2", 8, "van")]
    routes = solve_vrp("D", stops, vehicles, tfn, {"van": 1}, max_route_min=200)
    served = sorted(i for _, seq in routes for i in seq)
    assert served == [0, 1, 2, 3]
    for vi, seq in routes:
        assert sum(stops[i].load for i in seq) <= vehicles[vi].capacity
    # Consolidation: the solver groups nearby stops (A with B, C with E).
    groups = sorted(sorted(stops[i].node for i in seq) for _, seq in routes)
    assert groups == [["A", "B"], ["C", "E"]]


def test_vrp_drops_infeasible_stop_instead_of_failing():
    stops = [Stop("A", 4), Stop("C", 50)]
    routes = solve_vrp("D", stops, [VehicleSpec("v1", 8, "van")], tfn, {"van": 1})
    assert [i for _, seq in routes for i in seq] == [0]


_TIE_SCRIPT = """
import sys
sys.path.insert(0, {src!r})
from agentic_scm.models.routing import Stop, VehicleSpec, solve_vrp
stops = [Stop("A", 7.1, 60.0), Stop("A", 3.6, 470.0), Stop("A", 4.5, 60.0)]
print(solve_vrp("D", stops, [VehicleSpec("v", 7.0, "van")], lambda a, b, vt: 0 if a == b else 39.0, {{"van": 5}}))
"""


def test_vrp_breaks_exact_ties_the_same_way_in_every_process():
    # Three orders for the same shop; only one of the two smaller ones fits the van, and serving either costs the
    # same travel time. Without a tie-break OR-Tools returned either one, depending on the process.
    import os
    import subprocess
    import sys
    from pathlib import Path
    src = str(Path(__file__).resolve().parents[1] / "src")
    outs = set()
    for seed in ("1", "2", "3", "4"):
        env = dict(os.environ, PYTHONHASHSEED=seed)
        outs.add(subprocess.run([sys.executable, "-c", _TIE_SCRIPT.format(src=src)], capture_output=True, text=True,
                                env=env, check=True).stdout.strip())
    assert outs == {"[(0, [2])]"}  # the urgent order (due in 60 minutes) is the one served


def test_baseline_routers():
    stops = [Stop("A", 2), Stop("C", 2)]
    v = [VehicleSpec("m1", 6, "motorcycle"), VehicleSpec("m2", 6, "motorcycle")]
    assert len(direct_trips(stops, v)) == 2
    g = greedy_routes("D", stops, v, tfn, {"motorcycle": 1}, max_route_min=200)
    assert sum(len(s) for _, s in g) == 2
