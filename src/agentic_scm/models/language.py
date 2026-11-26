"""Layer 4 / Layer 5 — Natural-language order intake: a frontier language model with a rule-based fallback.

Messages arrive from WhatsApp, the mobile app, or USSD free text in English, Nigerian Pidgin, or a mix. The
output is a structured request: ``intent`` (place_order, track_order, cancel_order, check_stock), ``sku``,
``qty``, ``zone`` and ``order_id``.

* ``RuleParser`` — deterministic lexicon and pattern rules, written from the development set only. It is the
  offline fallback: it needs no network and no model.
* ``ClaudeParser`` — a frontier model (Anthropic Claude) called through the Messages API. The model must answer
  by calling one tool whose input schema enumerates the valid intents, products and zones, so it cannot invent
  values.
* ``FrontierFirst`` — the configuration used by the platform (v2): the frontier model reads every message; if the
  network or the model fails, or is too slow, the rules answer instead (Resilient AI).
* ``HybridParser`` — rules first, a model only when the rules cannot complete the request (kept for comparison).
* ``LocalSLM`` — the small local model (Qwen2.5 via llama.cpp) of the v1 design. It is no longer used by the
  platform and is kept only so that the archived v1 comparison can be reproduced.
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..config import REPO_ROOT

CATALOGUE = json.loads((REPO_ROOT / "data" / "nl_orders" / "catalogue.json").read_text(encoding="utf-8"))
INTENTS = CATALOGUE["intents"]
SKUS = list(CATALOGUE["products"])
ZONE_NAMES = CATALOGUE["zones"]  # id -> name
NAME_TO_ZONE = {v: k for k, v in ZONE_NAMES.items()}

PRODUCT_LEXICON = [  # longest phrases first
    ("vegetable oil", "veg_oil_5l"), ("cooking oil", "veg_oil_5l"), ("washing powder", "detergent_pack"),
    ("soap powder", "detergent_pack"), ("pure water", "water_bag"), ("sachet water", "water_bag"),
    ("water bag", "water_bag"), ("indomie", "noodles_carton"), ("noodles", "noodles_carton"),
    ("noodle", "noodles_carton"), ("detergent", "detergent_pack"), ("omo", "detergent_pack"),
    ("tomatoes", "tomato_basket"), ("tomato", "tomato_basket"), ("rice", "rice_50kg"), ("oil", "veg_oil_5l"),
    ("water", "water_bag"), ("ctns", "noodles_carton"), ("ctn", "noodles_carton"),
]
ZONE_LEXICON = [
    ("victoria island", "R18"), ("lagos island", "R03"), ("computer village", "R07"), ("mile 12", "R01"),
    ("mile12", "R01"), ("balogun", "R03"), ("oshodi", "R02"), ("ikoyi", "R04"), ("alaba", "R05"),
    ("tejuosho", "R06"), ("yaba", "R06"), ("ikeja", "R07"), ("agege", "R08"), ("ikorodu", "R09"),
    ("ketu", "R10"), ("mushin", "R11"), ("ojuelegba", "R12"), ("surulere", "R12"), ("festac", "R13"),
    ("ikotun", "R14"), ("egbeda", "R15"), ("ajah", "R16"), ("lekki phase 1", "R17"), ("lekki", "R17"),
    ("ogba", "R19"), ("ojota", "R20"), ("v.i", "R18"), ("vi", "R18"),
]
NUMBER_WORDS = {"one": 1, "single": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
                "eight": 8, "nine": 9, "ten": 10}
UNIT_WORDS = r"(?:bag|bags|carton|cartons|ctn|ctns|pack|packs|basket|baskets|keg|kegs|gallon|gallons|bottle|bottles)"
SINGULAR_UNITS = r"\b(?:bag|carton|ctn|pack|basket|keg|gallon|bottle)\b"

CANCEL_PATTERNS = [r"\bcancel", r"\bno send\b", r"\bstop order\b", r"\bremove order\b", r"\bcomot order\b",
                   r"\bno longer need\b", r"\bdon'?t want it\b", r"\bno want (?:the|am|it)\b", r"\bno need am\b",
                   r"\bchange my mind\b"]
TRACK_PATTERNS = [r"\bwhere\b", r"\btrack", r"\bstatus\b", r"\breach\b", r"\barrived\b", r"\bupdate\b",
                  r"\bhow far\b", r"\bon its way\b", r"\bland\b", r"\btey\b", r"\bwait tire\b", r"\bnever come\b",
                  r"\bwhen will\b", r"\bwhen .* go reach\b", r"\bdon comot\b", r"\bbe delivered\b"]
STOCK_PATTERNS = [r"\bdo you (?:still )?have\b", r"\bin stock\b", r"\bavailab", r"\bdey\b\??", r"\buna (?:still )?get\b",
                  r"\bremain\b", r"\bleft\b", r"\bhow many\b", r"\bdon finish\b", r"\bwetin una get\b",
                  r"\bwhat products\b", r"\bstock check\b", r"\bare there\b", r"\bis there\b"]


def empty_request() -> dict[str, Any]:
    return {"intent": None, "sku": None, "qty": None, "zone": None, "order_id": None}


@dataclass
class RuleParser:
    name: str = "rules"

    def parse(self, text: str) -> dict[str, Any]:
        raw = text.strip()
        low = " " + re.sub(r"\s+", " ", raw.lower()) + " "
        out = empty_request()
        # Order id: explicit O-number or "order (number) N"; bare numbers only for track/cancel later.
        m = re.search(r"\bO(\d{2,6})\b", raw)
        oid = f"O{m.group(1)}" if m else None
        if not oid:
            m = re.search(r"order\s*(?:number|no\.?|#)?\s*(\d{2,6})\b", low)
            oid = f"O{m.group(1)}" if m else None
        if any(re.search(p, low) for p in CANCEL_PATTERNS):
            out["intent"] = "cancel_order"
        elif any(re.search(p, low) for p in TRACK_PATTERNS):
            out["intent"] = "track_order"
        elif any(re.search(p, low) for p in STOCK_PATTERNS):
            out["intent"] = "check_stock"
        if out["intent"] in ("cancel_order", "track_order"):
            if not oid:
                m = re.search(r"\b(\d{3,6})\b", low)
                oid = f"O{m.group(1)}" if m else None
            out["order_id"] = oid
            return out
        # Product and zone
        work = low
        for phrase, zone in ZONE_LEXICON:
            if re.search(r"(?<![a-z])" + re.escape(phrase) + r"(?![a-z])", work):
                out["zone"] = zone
                work = re.sub(r"(?<![a-z])" + re.escape(phrase) + r"(?![a-z])", " ", work)
                break
        for phrase, sku in PRODUCT_LEXICON:
            if re.search(r"(?<![a-z])" + re.escape(phrase) + r"(?![a-z])", work):
                out["sku"] = sku
                break
        if out["intent"] is None:
            out["intent"] = "place_order" if out["sku"] else None
        if out["intent"] == "place_order":
            out["qty"] = self._quantity(work)
        return out

    @staticmethod
    def _quantity(work: str) -> int | None:
        w = re.sub(r"\b\d+\s*(?:kg|litre|liter|litres|l)\b", " ", work)
        w = re.sub(r"\b\d+\s*hours?\b", " ", w)
        m = re.search(r"\bx\s*(\d{1,2})\b", w)
        if m:
            return int(m.group(1))
        m = re.search(r"\b(\d{1,2})\b", w)
        if m:
            return int(m.group(1))
        for word, n in NUMBER_WORDS.items():
            if re.search(r"\b" + word + r"\b", w):
                return n
        if re.search(r"\b(?:a|an)\s+" + UNIT_WORDS, w) or re.search(SINGULAR_UNITS, w):
            return 1
        return None


SYSTEM_PROMPT = """You turn customer messages for a Lagos supply-chain platform into JSON.
Messages may be in English, Nigerian Pidgin, or a mix.
intent: place_order (wants goods delivered), track_order (asks where/when an order is), cancel_order (wants to stop an order), check_stock (asks whether goods are available).
sku: one of rice_50kg (rice), veg_oil_5l (vegetable/cooking oil), noodles_carton (noodles, Indomie), detergent_pack (detergent, washing powder, Omo), water_bag (pure water, sachet water), tomato_basket (tomatoes); null if no product or if intent is track_order/cancel_order.
qty: integer number of items only for place_order when stated ("a bag" = 1); otherwise null.
zone: the Lagos delivery area named in the message, otherwise null.
order_id: for track_order/cancel_order, "O" followed by the order number digits; otherwise null.
Return only the JSON object."""

FEW_SHOT = [
    ("Abeg bring three bag rice come Ojota",
     {"intent": "place_order", "sku": "rice_50kg", "qty": 3, "zone": "Ojota", "order_id": None}),
    ("Where my order 640 dey?",
     {"intent": "track_order", "sku": None, "qty": None, "zone": None, "order_id": "O640"}),
    ("Please cancel my order 640",
     {"intent": "cancel_order", "sku": None, "qty": None, "zone": None, "order_id": "O640"}),
    ("Una get indomie for Ojuelegba?",
     {"intent": "check_stock", "sku": "noodles_carton", "qty": None, "zone": "Ojuelegba", "order_id": None}),
]


def json_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "intent": {"type": "string", "enum": INTENTS},
            "sku": {"anyOf": [{"type": "string", "enum": SKUS}, {"type": "null"}]},
            "qty": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
            "zone": {"anyOf": [{"type": "string", "enum": list(ZONE_NAMES.values())}, {"type": "null"}]},
            "order_id": {"anyOf": [{"type": "string"}, {"type": "null"}]},
        },
        "required": ["intent", "sku", "qty", "zone", "order_id"],
        "additionalProperties": False,
    }


@dataclass
class ClaudeParser:
    """Frontier-model parser: structured output constrained to a JSON schema that lists every valid value.

    Claude Sonnet 5.5 does not accept forced tool use (tool_choice "tool" or "any"), so the request uses the Messages
    API's structured outputs (output_config.format = json_schema), which guarantee a schema-valid JSON object."""

    name: str = "claude"
    model: str | None = None
    _client: Any = field(default=None, repr=False)

    def _tool(self) -> dict[str, Any]:
        return {"name": "record_request",
                "description": "Record the structured request contained in the customer's message.",
                "input_schema": json_schema()}

    def system(self) -> str:
        shots = "\n".join(f"Message: {q}\nRequest: {json.dumps(a)}" for q, a in FEW_SHOT)
        zones = ", ".join(ZONE_NAMES.values())
        return (SYSTEM_PROMPT
                + f"\nValid zone names: {zones}. Map local area names to the nearest of these only when the message "
                  "clearly names that area.\nExamples:\n" + shots)

    def parse(self, text: str) -> dict[str, Any]:
        if self._client is None:
            from .llm import Claude
            self._client = Claude(self.model)
        res = self._client.create(system=self.system(), max_tokens=300, temperature=0.0,
                                  output_config={"format": {"type": "json_schema", "schema": json_schema()}},
                                  messages=[{"role": "user", "content": text}])
        out = next(b.text for b in res.content if getattr(b, "type", None) == "text")
        return normalise(json.loads(out))


@dataclass
class FrontierFirst:
    """The v2 platform configuration: the frontier model reads every message; the rules answer if it fails."""

    rules: RuleParser
    llm: ClaudeParser | None
    name: str = "frontier_first"
    stats: dict[str, int] = field(default_factory=lambda: {"llm": 0, "rules": 0, "llm_errors": 0})

    def parse(self, text: str) -> dict[str, Any]:
        if self.llm is None:
            self.stats["rules"] += 1
            return self.rules.parse(text)
        try:
            out = self.llm.parse(text)
            self.stats["llm"] += 1
            return out
        except Exception:  # Resilient AI: no network, no key, or a model error -> deterministic parsing
            self.stats["llm_errors"] += 1
            return self.rules.parse(text)


@dataclass
class LocalSLM:
    model_path: str
    name: str = "slm"
    n_threads: int = 2
    n_ctx: int = 2048
    _llm: Any = field(default=None, repr=False)

    def load(self) -> "LocalSLM":
        from llama_cpp import Llama
        # llama.cpp reuses the key-value cache for the longest common prompt prefix between calls, so the fixed
        # system prompt and examples are processed once.
        self._llm = Llama(model_path=self.model_path, n_ctx=self.n_ctx, n_threads=self.n_threads, verbose=False,
                          seed=0)
        return self

    def messages(self, text: str) -> list[dict[str, str]]:
        msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
        for q, a in FEW_SHOT:
            msgs += [{"role": "user", "content": q}, {"role": "assistant", "content": json.dumps(a)}]
        msgs.append({"role": "user", "content": text})
        return msgs

    def parse(self, text: str) -> dict[str, Any]:
        if self._llm is None:
            self.load()
        res = self._llm.create_chat_completion(
            messages=self.messages(text), temperature=0.0, max_tokens=80,
            response_format={"type": "json_object", "schema": json_schema()})
        content = res["choices"][0]["message"]["content"]
        return normalise(json.loads(content))


def normalise(d: dict[str, Any]) -> dict[str, Any]:
    out = empty_request()
    out["intent"] = d.get("intent") if d.get("intent") in INTENTS else None
    out["sku"] = d.get("sku") if d.get("sku") in SKUS else None
    q = d.get("qty")
    out["qty"] = int(q) if isinstance(q, (int, float)) and q > 0 else None
    z = d.get("zone")
    out["zone"] = NAME_TO_ZONE.get(z, z if z in ZONE_NAMES else None)
    oid = d.get("order_id")
    if isinstance(oid, str):
        m = re.search(r"(\d{2,6})", oid)
        out["order_id"] = f"O{m.group(1)}" if m else None
    if out["intent"] in ("track_order", "cancel_order"):
        out["sku"] = out["qty"] = out["zone"] = None
    else:
        out["order_id"] = None
        if out["intent"] == "check_stock":
            out["qty"] = None
    return out


def executable(req: dict[str, Any]) -> bool:
    """Stricter gate examined post hoc (Section 4.5): every slot needed to act without a follow-up question."""
    i = req["intent"]
    if i is None:
        return False
    if i == "place_order":
        return all(req[k] is not None for k in ("sku", "qty", "zone"))
    if i == "check_stock":
        return req["sku"] is not None and req["zone"] is not None
    if i in ("track_order", "cancel_order"):
        return req["order_id"] is not None
    return True


def complete(req: dict[str, Any]) -> bool:
    if req["intent"] is None:
        return False
    if req["intent"] == "place_order":
        return req["sku"] is not None
    if req["intent"] == "check_stock":
        return req["sku"] is not None or req["zone"] is not None
    return True


@dataclass
class HybridParser:
    rules: RuleParser
    slm: Any
    name: str = "hybrid"
    gate: str = "minimal"  # "minimal" (evaluated configuration) or "strict" (post-hoc variant)
    stats: dict[str, int] = field(default_factory=lambda: {"rules": 0, "slm": 0, "slm_errors": 0})

    def parse(self, text: str) -> dict[str, Any]:
        r = self.rules.parse(text)
        accept = executable(r) if self.gate == "strict" else complete(r)
        if accept or self.slm is None:
            self.stats["rules"] += 1
            return r
        try:
            s = self.slm.parse(text)
            self.stats["slm"] += 1
            # Keep any slot the rules found when the model left it empty.
            for k in ("sku", "qty", "zone", "order_id"):
                if s[k] is None and r[k] is not None and s["intent"] == r["intent"]:
                    s[k] = r[k]
            return s
        except Exception:  # Resilient AI: degrade to deterministic parsing
            self.stats["slm_errors"] += 1
            return r


def default_model_path() -> Path:
    """The model the live service loads: AGENTIC_SCM_SLM_MODEL if set, else the 1.5B model if present
    (the more accurate one in the RQ4 evaluation), else the 0.5B model."""
    env = os.environ.get("AGENTIC_SCM_SLM_MODEL")
    if env:
        return Path(env)
    for name in ("qwen2.5-1.5b-instruct-q4_k_m.gguf", "qwen2.5-0.5b-instruct-q4_k_m.gguf"):
        if (REPO_ROOT / "models" / name).exists():
            return REPO_ROOT / "models" / name
    return REPO_ROOT / "models" / "qwen2.5-0.5b-instruct-q4_k_m.gguf"


def timed_parse(parser, text: str) -> tuple[dict[str, Any], float]:
    t0 = time.perf_counter()
    out = parser.parse(text)
    return out, (time.perf_counter() - t0) * 1000
