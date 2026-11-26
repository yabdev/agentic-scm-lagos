from agentic_scm.network.bus import Event, EventBus, SQLiteOutbox


def collect(bus):
    got = []
    bus.subscribe("sale", lambda ev, now: got.append(ev.id))
    return got


def test_store_and_forward_replays_in_order_without_loss():
    bus = EventBus(store_and_forward=True)
    got = collect(bus)
    bus.set_online("R01", False, 0)
    evs = [Event("sale", "R01", t, {"n": t}) for t in range(5)]
    for e in evs:
        assert bus.publish(e, e.time) is False
    assert got == [] and bus.pending("R01") == 5
    bus.set_online("R01", True, 10)
    assert got == [e.id for e in evs]
    assert bus.stats["dropped"] == 0 and bus.stats["replayed"] == 5
    assert max(bus.sync_delays) == 10


def test_online_only_bus_drops_events_while_offline():
    bus = EventBus(store_and_forward=False)
    got = collect(bus)
    bus.set_online("R01", False, 0)
    bus.publish(Event("sale", "R01", 1, {}), 1)
    bus.set_online("R01", True, 2)
    assert got == [] and bus.stats["dropped"] == 1


def test_duplicate_delivery_is_ignored():
    bus = EventBus()
    got = collect(bus)
    e = Event("sale", "R02", 0, {})
    bus.publish(e, 0)
    bus.redeliver(e, 1)
    assert got == [e.id] and bus.stats["duplicates_ignored"] == 1


def test_sqlite_outbox_is_durable_and_idempotent(tmp_path):
    path = tmp_path / "outbox.db"
    ob = SQLiteOutbox(path)
    e1, e2 = Event("sale", "H1", 1, {"a": 1}), Event("sale", "H1", 2, {"a": 2})
    ob.append("H1", e1)
    ob.append("H1", e2)
    ob.append("H1", e1)  # duplicate append ignored
    reopened = SQLiteOutbox(path)
    assert reopened.size("H1") == 2
    drained = reopened.drain("H1")
    assert [e.id for e in drained] == [e1.id, e2.id] and reopened.size() == 0
    assert reopened.mark_consumed(e1.id) is True and reopened.mark_consumed(e1.id) is False
