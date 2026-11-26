"""Layer 4 — Vehicle routing.

``solve_vrp`` builds a capacitated vehicle-routing model with a heterogeneous fleet, vehicle-specific travel
times, a maximum route duration, soft due times, and optional stops (a stop that cannot be served is left
for a later cycle). It uses Google OR-Tools (Laporte, 2009 reviews the problem family).

Determinism: the search is parallel cheapest insertion followed by greedy descent, which stops at a local optimum.
The wall-clock ``time_limit_ms`` is only a safety cap. If the cap were reached, the result would depend on machine
speed, so every call records its search status in ``SOLVE_STATS``; reported runs check that the cap was never
reached (``cap_reached == 0``). An earlier version used a 60 ms limit, which made a few runs machine-dependent.
OR-Tools also limits each large-neighbourhood sub-search by wall-clock time (``lns_time_limit``, 100 ms by
default), so that limit is set to the safety cap as well. Finally, when several plans cost exactly the same,
OR-Tools may return a different one in each process, so ties are removed from the objective (``_tie_break``
and distinct drop penalties, below), and the Fleet Agent hands routes to identical vehicles in a canonical order.

``greedy_routes`` (nearest-neighbour multi-stop) and ``direct_trips`` (one stop per trip) are baselines used in
the routing benchmark; ``direct_trips`` mirrors the non-agentic dispatcher.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from ortools.constraint_solver import pywrapcp, routing_enums_pb2


@dataclass
class Stop:
    node: str
    load: float
    due_min: float | None = None  # minutes from now; None = no deadline
    ref: object | None = None


@dataclass
class VehicleSpec:
    ref: object
    capacity: float
    vtype: str


TimeFn = Callable[[str, str, str], float]  # (a, b, vtype) -> minutes

DEFAULT_TIME_CAP_MS = 10_000  # safety cap only; see the module docstring
SOLVE_STATS = {"calls": 0, "cap_reached": 0}
_CAP_STATUSES = {2, 4}  # ROUTING_PARTIAL_SUCCESS_LOCAL_OPTIMUM_NOT_REACHED, ROUTING_FAIL_TIMEOUT


def _tie_break(i: int, j: int) -> int:
    """A fixed pseudo-random perturbation in [1, 60] for arc i -> j (1/10,000 minute units); identical in every run."""
    return 1 + ((i * 7919 + j * 104729 + i * j * 31) % 60)


def solve_vrp(depot: str, stops: list[Stop], vehicles: list[VehicleSpec], time_fn: TimeFn,
              service_min: dict[str, float], max_route_min: float = 240.0, late_penalty: int = 50,
              drop_penalty: int = 10_000_000, time_limit_ms: int = DEFAULT_TIME_CAP_MS) -> list[tuple[int, list[int]]]:
    """Return a list of (vehicle_index, [stop indices in visiting order])."""
    if not stops or not vehicles:
        return []
    nodes = [depot] + [s.node for s in stops]
    n, k = len(nodes), len(vehicles)
    types = sorted({v.vtype for v in vehicles})
    tmat = {vt: [[0 if i == j else int(round(time_fn(nodes[i], nodes[j], vt)
                                             + (service_min[vt] if i > 0 else 0)))
                  for j in range(n)] for i in range(n)] for vt in types}
    manager = pywrapcp.RoutingIndexManager(n, k, 0)
    routing = pywrapcp.RoutingModel(manager)
    # Travel times are whole minutes, so different plans often cost exactly the same (stops at the same shop, a
    # route and its reverse, which of two equal stops to leave for later). OR-Tools then picks one of the tied
    # plans in an order that can change from one process to the next, which made a few runs not exactly
    # reproducible. Costs are therefore expressed in 1/10,000 of a minute plus a small fixed perturbation per arc
    # (under 0.01 minutes), and stops carry slightly different drop penalties (more urgent stops cost more to
    # postpone), so that the optimum is unique without changing any choice that differs by a tenth of a minute.
    scale = 10_000
    cost = {vt: [[0 if i == j else tmat[vt][i][j] * scale + _tie_break(i, j) for j in range(n)] for i in range(n)]
            for vt in types}
    cb = {vt: routing.RegisterTransitMatrix(tmat[vt]) for vt in types}
    ccb = {vt: routing.RegisterTransitMatrix(cost[vt]) for vt in types}
    vcb = [cb[v.vtype] for v in vehicles]
    for vi in range(k):
        routing.SetArcCostEvaluatorOfVehicle(ccb[vehicles[vi].vtype], vi)
    loads = [0] + [int(round(s.load * 10)) for s in stops]
    dcb = routing.RegisterUnaryTransitVector(loads)
    routing.AddDimensionWithVehicleCapacity(dcb, 0, [int(v.capacity * 10) for v in vehicles], True, "Load")
    routing.AddDimensionWithVehicleTransits(vcb, 0, int(max_route_min), True, "Time")
    tdim = routing.GetDimensionOrDie("Time")
    urgency = sorted(range(len(stops)), key=lambda i: (stops[i].due_min is None, stops[i].due_min or 0.0, i))
    rank = {si: r for r, si in enumerate(urgency)}
    for si, s in enumerate(stops, start=1):
        idx = manager.NodeToIndex(si)
        if s.due_min is not None:
            tdim.SetCumulVarSoftUpperBound(idx, max(0, int(s.due_min)), late_penalty * scale)
        routing.AddDisjunction([idx], drop_penalty * scale + 10 * (len(stops) - rank[si - 1]))
    params = pywrapcp.DefaultRoutingSearchParameters()
    params.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.PARALLEL_CHEAPEST_INSERTION
    params.local_search_metaheuristic = routing_enums_pb2.LocalSearchMetaheuristic.GREEDY_DESCENT
    params.time_limit.FromMilliseconds(time_limit_ms)
    params.lns_time_limit.FromMilliseconds(time_limit_ms)  # no wall-clock cut-off inside sub-searches either
    sol = routing.SolveWithParameters(params)
    SOLVE_STATS["calls"] += 1
    if routing.status() in _CAP_STATUSES:
        SOLVE_STATS["cap_reached"] += 1
    if sol is None:
        return []
    routes = []
    for vi in range(k):
        idx = routing.Start(vi)
        seq = []
        while not routing.IsEnd(idx):
            node = manager.IndexToNode(idx)
            if node:
                seq.append(node - 1)
            idx = sol.Value(routing.NextVar(idx))
        if seq:
            routes.append((vi, seq))
    return routes


def route_minutes(depot: str, nodes: list[str], vtype: str, time_fn: TimeFn, service: float) -> float:
    cur, total = depot, 0.0
    for nd in nodes:
        total += time_fn(cur, nd, vtype) + service
        cur = nd
    return total + time_fn(cur, depot, vtype)


def greedy_routes(depot: str, stops: list[Stop], vehicles: list[VehicleSpec], time_fn: TimeFn,
                  service_min: dict[str, float], max_route_min: float = 240.0) -> list[tuple[int, list[int]]]:
    """Nearest-neighbour construction: fill each vehicle in turn with the nearest feasible stop."""
    left = set(range(len(stops)))
    routes = []
    for vi, v in enumerate(vehicles):
        cur, cap, seq, elapsed = depot, v.capacity, [], 0.0
        while left:
            cand = [(time_fn(cur, stops[i].node, v.vtype), i) for i in left if stops[i].load <= cap + 1e-9]
            cand = [(t, i) for t, i in cand
                    if elapsed + t + service_min[v.vtype] + time_fn(stops[i].node, depot, v.vtype) <= max_route_min]
            if not cand:
                break
            t, i = min(cand)
            elapsed += t + service_min[v.vtype]
            cap -= stops[i].load
            cur = stops[i].node
            seq.append(i)
            left.discard(i)
        if seq:
            routes.append((vi, seq))
    return routes


def direct_trips(stops: list[Stop], vehicles: list[VehicleSpec]) -> list[tuple[int, list[int]]]:
    """One stop per vehicle trip in first-come order (the baseline dispatcher)."""
    routes, used = [], set()
    for i, s in enumerate(stops):
        for vi, v in enumerate(vehicles):
            if vi not in used and s.load <= v.capacity + 1e-9:
                routes.append((vi, [i]))
                used.add(vi)
                break
    return routes
