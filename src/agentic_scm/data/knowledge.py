"""Layer 3 — Data ingestion: operational store, supply-network knowledge graph, and a retrieval index.

* ``OperationalStore``: SQLite tables for orders, decisions, and ingested events (live service).
* ``build_knowledge_graph``: a NetworkX graph of hubs, retail zones, products and vehicles with road links
  (free-flow minutes and km from OSRM) and service relationships. Agents and services query it, e.g. to find
  which hubs can serve a zone in order of travel time.
* ``RetrievalIndex``: a small TF-IDF index over the platform's knowledge documents (delivery policy, service
  areas, outage procedures, product catalogue) used for retrieval-augmented answers and explanations.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path

import networkx as nx
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

from ..config import REPO_ROOT, TwinConfig


class OperationalStore:
    def __init__(self, path: str | Path = ":memory:"):
        self._lock = threading.Lock()
        self.conn = sqlite3.connect(str(path), check_same_thread=False)
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS orders (id TEXT PRIMARY KEY, zone TEXT, sku TEXT, qty INTEGER, channel TEXT,
                created REAL, due REAL, hub TEXT, status TEXT, delivered REAL, text TEXT);
            CREATE TABLE IF NOT EXISTS events (id TEXT PRIMARY KEY, topic TEXT, source TEXT, time REAL, payload TEXT);
            CREATE TABLE IF NOT EXISTS decisions (seq INTEGER PRIMARY KEY AUTOINCREMENT, t REAL, agent TEXT,
                action TEXT, reason TEXT);
            """
        )

    def upsert_order(self, o, text: str | None = None) -> None:
        with self._lock:
            self.conn.execute(
                "INSERT OR REPLACE INTO orders VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (o.id, o.zone, o.sku, o.qty, o.channel, o.created, o.due, o.hub, o.status, o.delivered, text))
            self.conn.commit()

    def record_event(self, ev) -> bool:
        with self._lock:
            cur = self.conn.execute("INSERT OR IGNORE INTO events VALUES (?,?,?,?,?)",
                                    (ev.id, ev.topic, ev.source, ev.time, json.dumps(ev.payload)))
            self.conn.commit()
            return cur.rowcount == 1

    def record_decision(self, d: dict) -> None:
        with self._lock:
            reason = {k: v for k, v in d.items() if k not in ("t", "agent", "action")}
            self.conn.execute("INSERT INTO decisions(t, agent, action, reason) VALUES (?,?,?,?)",
                              (d["t"], d["agent"], d["action"], json.dumps(reason, default=str)))
            self.conn.commit()

    def count(self, table: str) -> int:
        with self._lock:
            return self.conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]


def build_knowledge_graph(cfg: TwinConfig) -> nx.MultiDiGraph:
    g = nx.MultiDiGraph()
    for nid in cfg.ids:
        n = cfg.nodes[nid]
        g.add_node(nid, type=n.kind, name=n.name, lat=n.lat, lon=n.lon, island=n.island, weight=n.weight)
    for a in cfg.ids:
        for b in cfg.ids:
            if a != b:
                g.add_edge(a, b, key="road", relation="road", minutes=cfg.free_flow(a, b), km=cfg.km(a, b),
                           crosses_lagoon=cfg.crosses_lagoon(a, b))
    for p in cfg.raw["products"]:
        g.add_node(p["sku"], type="product", name=p["name"], volume=p["volume"], perishable=p["perishable"])
        for h in cfg.hubs:
            g.add_edge(h, p["sku"], key="stocks", relation="stocks")
    for r in cfg.retailers:
        g.add_edge(cfg.nearest_hub(r), r, key="serves", relation="serves")
    for h in cfg.hubs:
        for vt, k in cfg.raw["fleet"]["per_hub"][h].items():
            for i in range(k):
                vid = f"{h}-{vt}-{i + 1}"
                g.add_node(vid, type="vehicle", vtype=vt, capacity=cfg.raw["fleet"]["capacity_units"][vt])
                g.add_edge(vid, h, key="based_at", relation="based_at")
    mk = cfg.raw.get("market", {})
    for c, d in mk.get("suppliers", {}).items():
        g.add_node(c, type="company", name=d["name"])
        for h in d["hubs"]:
            g.add_edge(c, h, key="owns", relation="owns")
    for u, d in mk.get("upstream", {}).items():
        g.add_node(u, type=d["kind"], name=d["name"], site=d["site"])
        for s in d["sells"]:
            g.add_edge(u, s, key="sells", relation="sells", price_factor=d["sells"][s])
    for o, name in mk.get("fleet_owners", {}).items():
        g.add_node(o, type="fleet_owner", name=name)
    return g


def hubs_for_zone(g: nx.MultiDiGraph, zone: str) -> list[tuple[str, float]]:
    """Hubs ordered by free-flow travel time to a zone (knowledge-graph query)."""
    out = [(h, d["minutes"]) for h, _, k, d in g.in_edges(zone, keys=True, data=True)
           if k == "road" and g.nodes[h]["type"] == "hub"]
    return sorted(out, key=lambda x: x[1])


class RetrievalIndex:
    def __init__(self, folder: str | Path | None = None):
        folder = Path(folder) if folder else REPO_ROOT / "data" / "knowledge"
        self.passages: list[tuple[str, str]] = []
        for f in sorted(folder.glob("*.md")):
            for block in f.read_text(encoding="utf-8").split("\n\n"):
                block = block.strip()
                if len(block) > 30 and not block.startswith("#"):
                    self.passages.append((f.stem, block))
        self.vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        self.mat = self.vec.fit_transform([p for _, p in self.passages])

    def search(self, query: str, k: int = 3) -> list[dict]:
        sims = linear_kernel(self.vec.transform([query]), self.mat).ravel()
        idx = sims.argsort()[::-1][:k]
        return [{"doc": self.passages[i][0], "text": self.passages[i][1], "score": float(sims[i])} for i in idx
                if sims[i] > 0]
