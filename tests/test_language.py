import json
from pathlib import Path

from agentic_scm.models.language import HybridParser, RuleParser, normalise

DEV = Path(__file__).resolve().parents[1] / "data" / "nl_orders" / "dev.jsonl"


def test_rule_parser_handles_development_set():
    rows = [json.loads(line) for line in DEV.read_text(encoding="utf-8").splitlines()]
    rp = RuleParser()
    wrong = [r["id"] for r in rows if rp.parse(r["text"]) != {k: r[k] for k in ("intent", "sku", "qty", "zone", "order_id")}]
    assert wrong == []


def test_quantity_ignores_pack_sizes_and_place_names():
    rp = RuleParser()
    assert rp.parse("Send one 5 litre vegetable oil to Ikoyi")["qty"] == 1
    assert rp.parse("Need a 50kg bag of rice in Egbeda")["qty"] == 1
    assert rp.parse("One carton of Indomie to Lekki Phase 1")["qty"] == 1


def test_normalise_maps_zone_names_and_order_ids():
    out = normalise({"intent": "track_order", "sku": "rice_50kg", "qty": 2, "zone": "Yaba", "order_id": "order 77"})
    assert out == {"intent": "track_order", "sku": None, "qty": None, "zone": None, "order_id": "O77"}
    out = normalise({"intent": "place_order", "sku": "rice_50kg", "qty": 2, "zone": "Yaba", "order_id": None})
    assert out["zone"] == "R06"


class BrokenSLM:
    def parse(self, text):
        raise RuntimeError("model unavailable")


def test_hybrid_falls_back_to_rules_when_model_fails():
    hp = HybridParser(RuleParser(), BrokenSLM())
    out = hp.parse("hello there")  # incomplete for rules -> model consulted -> fails -> rules result
    assert hp.stats["slm_errors"] == 1 and out["intent"] is None
    assert hp.parse("Abeg bring two bag rice come Yaba")["sku"] == "rice_50kg"


class EchoSLM:
    def __init__(self):
        self.calls = 0

    def parse(self, text):
        self.calls += 1
        return {"intent": "place_order", "sku": "rice_50kg", "qty": 2, "zone": "R06", "order_id": None}


def test_strict_gate_consults_model_when_a_required_slot_is_missing():
    minimal, strict = HybridParser(RuleParser(), EchoSLM()), HybridParser(RuleParser(), EchoSLM(), gate="strict")
    text = "Abeg bring two bag rice come Ybaa"  # misspelt place: complete for the minimal gate, not for the strict one
    assert minimal.parse(text)["zone"] is None and minimal.slm.calls == 0
    assert strict.parse(text)["zone"] == "R06" and strict.slm.calls == 1
    strict.parse("Abeg bring two bag rice come Yaba")  # every slot filled by the rules: model not consulted
    assert strict.slm.calls == 1


def test_frontier_first_uses_the_model_and_falls_back_to_rules_on_failure():
    from agentic_scm.models.language import FrontierFirst
    ok = FrontierFirst(RuleParser(), EchoSLM())
    assert ok.parse("anything")["zone"] == "R06" and ok.stats["llm"] == 1
    bad = FrontierFirst(RuleParser(), BrokenSLM())
    out = bad.parse("Abeg bring two bag rice come Yaba")
    assert bad.stats["llm_errors"] == 1 and out["sku"] == "rice_50kg" and out["qty"] == 2


def test_claude_parser_schema_lists_every_valid_value():
    from agentic_scm.models.language import ClaudeParser, INTENTS, SKUS, ZONE_NAMES
    tool = ClaudeParser()._tool()
    props = tool["input_schema"]["properties"]
    assert props["intent"]["enum"] == INTENTS and set(props["sku"]["anyOf"][0]["enum"]) == set(SKUS)
    assert set(props["zone"]["anyOf"][0]["enum"]) == set(ZONE_NAMES.values())


def test_env_file_accepts_a_bare_key_and_utf16(tmp_path, monkeypatch):
    # A .env holding only the pasted key, or saved by Notepad as UTF-16, must still configure the model.
    from agentic_scm.models import llm
    for content, enc in (("sk-ant-test-123\n", "utf-8"), ("ANTHROPIC_API_KEY=sk-ant-test-456\n", "utf-16")):
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        p = tmp_path / ".env"
        p.write_bytes(content.encode(enc))
        llm.load_env(p)
        import os
        assert os.environ["ANTHROPIC_API_KEY"] == content.strip().split("=")[-1]
