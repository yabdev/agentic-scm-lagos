import pytest

from agentic_scm.agents.agents import make_controller
from agentic_scm.config import load_config
from agentic_scm.physical.twin import Twin

SHORT = {"time": {"run_days": 5, "warmup_days": 1}}


def run(policy, scenario="normal", seed=3):
    ctrl, sf = make_controller(policy, seed)
    m = Twin(load_config(overrides=SHORT), ctrl, scenario=scenario, seed=seed, store_and_forward=sf).run()
    m.pop("daily")
    return m


def test_same_seed_is_reproducible():
    assert run("B0") == run("B0")


def test_common_random_numbers_give_identical_demand_across_policies():
    cfg = load_config(overrides=SHORT)
    a = Twin(cfg, make_controller("B0", 1)[0], seed=1)
    b = Twin(cfg, make_controller("A1", 1)[0], seed=1)
    assert (a.sim_demand == b.sim_demand).all() and a.order_plan == b.order_plan


@pytest.mark.parametrize("policy", ["B0", "A1", "A1-noPrice", "A1-noForecast", "A1-noCoord", "A1-noSF"])
def test_every_policy_runs_end_to_end(policy):
    m = run(policy)
    assert 0.5 < m["fill_rate"] <= 1.0 and m["orders"] > 0 and m["vehicle_km"] > 0


def test_online_only_architecture_loses_events_and_store_and_forward_does_not():
    b0 = run("B0", "connectivity")
    a1 = run("A1", "connectivity")
    assert b0["events_dropped"] > 0 and a1["events_dropped"] == 0 and a1["events_replayed"] > 0


def test_orchestrator_reallocates_when_hubs_go_offline():
    assert run("A1", "power")["reallocations"] > 0
    assert run("A1-noCoord", "power")["reallocations"] == 0


def test_surge_calendar_only_in_surge_scenario():
    cfg = load_config(overrides=SHORT)
    assert not Twin(cfg, make_controller("B0", 1)[0], scenario="normal", seed=1).sim_event.any()
    full = load_config()
    assert Twin(full, make_controller("B0", 1)[0], scenario="surge", seed=1).sim_event.sum() == 3


TRACE_DEMAND = {"trace": {"file": "data/processed/online_retail_daily.csv", "min_coverage": 0.7}}


def test_trace_demand_uses_real_records_with_common_random_numbers():
    import numpy as np
    from agentic_scm.physical.twin import load_demand_trace
    cfg = load_config(overrides={**SHORT, "demand": TRACE_DEMAND})
    a = Twin(cfg, make_controller("B0", 101)[0], seed=101)
    b = Twin(cfg, make_controller("A1", 101)[0], seed=101)
    c = Twin(cfg, make_controller("B0", 102)[0], seed=102)
    assert (a.sim_demand == b.sim_demand).all()          # same real window for every policy
    assert not (a.sim_demand == c.sim_demand).all()      # another seed, another window
    series = load_demand_trace(TRACE_DEMAND["trace"]["file"], 0.7, 120)
    assert series.shape[0] == 120 and np.allclose(series.mean(axis=1), 1.0)


def test_bounded_error_scaling_prevents_runaway_stock_on_real_demand():
    # Seed 112 selects a real-demand window in which the unbounded v1 rule's stock ran away; A1 uses the bounded rule.
    cfg = load_config(overrides={"demand": TRACE_DEMAND})
    peaks = {}
    for policy in ("A1", "A1-unbounded"):
        ctrl, sf = make_controller(policy, 112)
        m = Twin(cfg, ctrl, seed=112, store_and_forward=sf).run()
        peaks[policy] = max(d["held_units"] for d in m["daily"])
    assert peaks["A1"] < 0.5 * peaks["A1-unbounded"]


def _twin(policy, scenario="normal", seed=3):
    ctrl, sf = make_controller(policy, seed)
    t = Twin(load_config(overrides=SHORT), ctrl, scenario=scenario, seed=seed, store_and_forward=sf)
    m = t.run()
    return t, m


def test_price_optimising_agents_pay_less_than_list_price():
    _, b0 = _twin("B0")
    _, a1 = _twin("A1")
    _, nop = _twin("A1-noPrice")
    assert a1["goods_price_index"] < 0.99 < b0["goods_price_index"] and abs(nop["goods_price_index"] - 1) < 0.01


def test_every_purchase_and_sale_is_priced_and_wallets_balance():
    t, m = _twin("A1")
    assert m["consumer_goods_ngn"] > 0 and m["purchase_ngn"] > 0 and m["fees_ngn"] > 0
    cost = t.raw["fleet"]["cost_per_km_ngn"]
    for v in t.vehicles:
        assert abs(v.driver_margin + v.owner_margin - (v.revenue - v.km_all * cost[v.vtype])) < 1e-6 * max(v.revenue, 1)
        if v.owner == "IND":
            assert v.owner_margin == 0


def test_contract_net_awards_each_route_to_the_lowest_bid():
    t, _ = _twin("A1")
    awards = [d for d in t.decision_log if d["action"] == "award"]
    assert awards and all(d["next_bid"] is None or d["bid"] <= d["next_bid"] for d in awards)


def test_supplier_agent_pays_more_only_when_the_cheap_importer_would_arrive_too_late():
    t, _ = _twin("A1", "surge", seed=101)
    buys = [d for d in t.decision_log if d["action"] == "buy_stock"]
    assert buys
    for d in buys:
        if d["seller_name"] != d["cheapest"]:
            assert d["cover_days"] < d["cheapest_lead_p90"]


def test_dynamic_prices_stay_within_floor_and_cap():
    t, _ = _twin("A1")
    dp = t.raw["market"]["dynamic_pricing"]
    mults = [t.price_mult[h][s] for h in t.hubs for s in t.skus]
    assert min(mults) >= dp["floor"] - 1e-9 and max(mults) <= dp["cap"] + 1e-9


def test_replenishment_larger_than_every_vehicle_at_a_hub_is_still_delivered():
    """Regression (found 4 Nov 2026): at a hub without a truck, a shop's replenishment job larger than the van was
    capped at the truck's capacity, never fitted a route, and stayed pending for the rest of the run."""
    cfg = load_config(overrides=SHORT)
    ctrl, sf = make_controller("A1", 3)
    tw = Twin(cfg, ctrl, seed=3, store_and_forward=sf)
    caps = cfg.raw["fleet"]["capacity_units"] if hasattr(cfg, "raw") else tw.raw["fleet"]["capacity_units"]
    hub = next(h for h in tw.pending
               if max(v.capacity for v in tw.idle_vehicles(h, "replenishment")) < max(caps[v] for v in tw.raw["fleet"]["roles"]["replenishment"]))
    van = max(v.capacity for v in tw.idle_vehicles(hub, "replenishment"))
    shop = next(iter(tw.stock))
    sku = "water_bag"
    vol = tw.cfg.product(sku)["volume"]
    qty = int(van / vol) + 5
    tw.hub_stock[hub][sku] = max(tw.hub_stock[hub][sku], 10 * qty)
    job = tw.create_replen(hub, shop, sku, qty)
    ctrl.fleet.dispatch(hub, tw.env.now)
    assert job.qty < qty  # part of the job was loaded onto the van instead of waiting forever
