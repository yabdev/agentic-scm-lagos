"""Layer 2 — Cloud integration and network.

An event bus that connects edge nodes (hubs, retailers, vehicles) with the platform. Each edge node has a
connectivity state. When a node is offline:

* with store-and-forward enabled, events are appended to the node's local outbox and replayed in order
  when the node reconnects (at-least-once delivery; consumers de-duplicate by event id);
* without store-and-forward (the "online-only" architecture of the baseline), events are dropped.

The in-memory outbox is used inside the simulation for speed. ``SQLiteOutbox`` provides the same semantics
with durable storage and is used by the live API service; both are covered by the test suite.
"""

from __future__ import annotations

import itertools
import json
import sqlite3
import threading
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

_ids = itertools.count(1)


@dataclass
class Event:
    topic: str
    source: str
    time: float
    payload: dict[str, Any]
    id: str = field(default_factory=lambda: f"e{next(_ids)}")


Handler = Callable[[Event, float], None]


class EventBus:
    def __init__(self, store_and_forward: bool = True, outbox_capacity: int = 100_000):
        self.store_and_forward = store_and_forward
        self.outbox_capacity = outbox_capacity
        self._subs: dict[str, list[Handler]] = defaultdict(list)
        self._online: dict[str, bool] = {}
        self._outbox: dict[str, deque[Event]] = defaultdict(deque)
        self._seen: set[str] = set()
        self.stats: Counter = Counter()
        self.sync_delays: list[float] = []
        self.offline_since: dict[str, float] = {}

    # -- connectivity -------------------------------------------------------
    def is_online(self, node: str) -> bool:
        return self._online.get(node, True)

    def set_online(self, node: str, online: bool, now: float) -> None:
        was = self.is_online(node)
        self._online[node] = online
        if was and not online:
            self.offline_since[node] = now
            self.stats["disconnects"] += 1
        elif online and not was:
            self.offline_since.pop(node, None)
            self._flush(node, now)

    # -- pub/sub ------------------------------------------------------------
    def subscribe(self, topic: str, handler: Handler) -> None:
        self._subs[topic].append(handler)

    def publish(self, event: Event, now: float) -> bool:
        """Publish an event from its source node. Returns True if delivered now."""
        self.stats["published"] += 1
        if self.is_online(event.source):
            self._deliver(event, now)
            return True
        if self.store_and_forward and len(self._outbox[event.source]) < self.outbox_capacity:
            self._outbox[event.source].append(event)
            self.stats["queued"] += 1
            return False
        self.stats["dropped"] += 1
        return False

    def redeliver(self, event: Event, now: float) -> None:
        """Simulate an at-least-once duplicate delivery (used in tests and replay)."""
        self._deliver(event, now)

    def pending(self, node: str | None = None) -> int:
        if node is not None:
            return len(self._outbox[node])
        return sum(len(q) for q in self._outbox.values())

    def _flush(self, node: str, now: float) -> None:
        q = self._outbox[node]
        while q:
            ev = q.popleft()
            self.sync_delays.append(now - ev.time)
            self.stats["replayed"] += 1
            self._deliver(ev, now)

    def _deliver(self, event: Event, now: float) -> None:
        if event.id in self._seen:
            self.stats["duplicates_ignored"] += 1
            return
        self._seen.add(event.id)
        self.stats["delivered"] += 1
        for handler in self._subs.get(event.topic, ()):  # topic handlers
            handler(event, now)
        for handler in self._subs.get("*", ()):  # wildcard observers (dashboards, logs)
            handler(event, now)


class SQLiteOutbox:
    """Durable per-node outbox with in-order replay and idempotent consumption (live service)."""

    def __init__(self, path: str | Path):
        self._lock = threading.Lock()
        self.conn = sqlite3.connect(str(path), check_same_thread=False)
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS outbox (seq INTEGER PRIMARY KEY AUTOINCREMENT, node TEXT, event_id TEXT UNIQUE,"
            " topic TEXT, time REAL, payload TEXT)"
        )
        self.conn.execute("CREATE TABLE IF NOT EXISTS consumed (event_id TEXT PRIMARY KEY)")
        self.conn.commit()

    def append(self, node: str, event: Event) -> None:
        with self._lock:
            self.conn.execute(
                "INSERT OR IGNORE INTO outbox(node, event_id, topic, time, payload) VALUES (?,?,?,?,?)",
                (node, event.id, event.topic, event.time, json.dumps(event.payload)),
            )
            self.conn.commit()

    def drain(self, node: str) -> list[Event]:
        with self._lock:
            rows = self.conn.execute(
                "SELECT seq, event_id, topic, time, payload FROM outbox WHERE node=? ORDER BY seq", (node,)
            ).fetchall()
            self.conn.execute("DELETE FROM outbox WHERE node=?", (node,))
            self.conn.commit()
        return [Event(topic=t, source=node, time=tm, payload=json.loads(p), id=eid) for _, eid, t, tm, p in rows]

    def mark_consumed(self, event_id: str) -> bool:
        """Return True the first time an event id is consumed, False for duplicates."""
        with self._lock:
            cur = self.conn.execute("INSERT OR IGNORE INTO consumed(event_id) VALUES (?)", (event_id,))
            self.conn.commit()
            return cur.rowcount == 1

    def size(self, node: str | None = None) -> int:
        with self._lock:
            if node is None:
                return self.conn.execute("SELECT COUNT(*) FROM outbox").fetchone()[0]
            return self.conn.execute("SELECT COUNT(*) FROM outbox WHERE node=?", (node,)).fetchone()[0]
