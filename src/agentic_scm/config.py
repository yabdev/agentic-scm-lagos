"""Configuration loading for the twin and experiments."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "twin_lagos.yaml"


@dataclass
class Node:
    id: str
    kind: str  # "hub" | "retailer"
    name: str
    lat: float
    lon: float
    island: bool = False
    weight: float = 1.0


@dataclass
class TwinConfig:
    raw: dict[str, Any]
    nodes: dict[str, Node]
    ids: list[str]
    dur_min: list[list[float]]  # free-flow minutes between node indices
    dist_km: list[list[float]]
    index: dict[str, int] = field(default_factory=dict)
    upstream_sites: dict[str, dict[str, Any]] = field(default_factory=dict)  # importer/manufacturer locations (map only)

    @property
    def hubs(self) -> list[str]:
        return [n for n in self.ids if self.nodes[n].kind == "hub"]

    @property
    def retailers(self) -> list[str]:
        return [n for n in self.ids if self.nodes[n].kind == "retailer"]

    @property
    def skus(self) -> list[str]:
        return [p["sku"] for p in self.raw["products"]]

    def product(self, sku: str) -> dict[str, Any]:
        return next(p for p in self.raw["products"] if p["sku"] == sku)

    def free_flow(self, a: str, b: str) -> float:
        return self.dur_min[self.index[a]][self.index[b]]

    def km(self, a: str, b: str) -> float:
        return self.dist_km[self.index[a]][self.index[b]]

    def crosses_lagoon(self, a: str, b: str) -> bool:
        return self.nodes[a].island != self.nodes[b].island

    def nearest_hub(self, node: str) -> str:
        return min(self.hubs, key=lambda h: self.free_flow(h, node))


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def load_config(path: str | Path | None = None, overrides: dict[str, Any] | None = None) -> TwinConfig:
    path = Path(path) if path else DEFAULT_CONFIG
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if overrides:
        _deep_update(raw, overrides)
    nodes_doc = json.loads((REPO_ROOT / raw["network"]["nodes_file"]).read_text(encoding="utf-8"))
    table = json.loads((REPO_ROOT / raw["network"]["travel_table_file"]).read_text(encoding="utf-8"))
    island = set(raw["network"]["island_nodes"])
    weights = raw["demand"]["retailer_weight"]
    nodes: dict[str, Node] = {}
    for n in nodes_doc["nodes"]:
        nodes[n["id"]] = Node(
            id=n["id"], kind=n["kind"], name=n["name"], lat=n["lat"], lon=n["lon"],
            island=n["id"] in island, weight=float(weights.get(n["id"], weights["default"])),
        )
    ids = list(table["ids"])
    if [n for n in ids] != [n["id"] for n in nodes_doc["nodes"]]:
        raise ValueError("Travel table ids do not match node file order")
    dur = [[(v or 0.0) / 60.0 for v in row] for row in table["durations_s"]]
    dist = [[(v or 0.0) / 1000.0 for v in row] for row in table["distances_m"]]
    cfg = TwinConfig(raw=raw, nodes=nodes, ids=ids, dur_min=dur, dist_km=dist)
    cfg.index = {nid: i for i, nid in enumerate(ids)}
    cfg.upstream_sites = {u["id"]: u for u in nodes_doc.get("upstream", [])}
    return cfg


def _deep_update(base: dict, upd: dict) -> None:
    for k, v in upd.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _deep_update(base[k], v)
        else:
            base[k] = v
