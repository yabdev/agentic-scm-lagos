"""Create a typo-perturbed copy of the held-out language test set (robustness check for RQ4).

The constructed test set was written by the same author as the rule parser, so rule accuracy on it is optimistic.
This script applies seeded, realistic typing errors (deletion, adjacent swap, or doubled letter) to two words of
four or more letters in each message, leaving order numbers intact. Gold labels are unchanged.
"""

import json
import random
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def perturb(text: str, rng: random.Random) -> str:
    words = text.split(" ")
    idx = [i for i, w in enumerate(words) if len(re.sub(r"\W", "", w)) >= 4 and not re.search(r"\d", w)]
    for i in rng.sample(idx, min(2, len(idx))):
        w = words[i]
        letters = [j for j, ch in enumerate(w) if ch.isalpha()]
        j = rng.choice(letters[1:]) if len(letters) > 1 else letters[0]
        op = rng.choice(["delete", "swap", "double"])
        if op == "delete":
            w = w[:j] + w[j + 1:]
        elif op == "swap" and j + 1 < len(w) and w[j + 1].isalpha():
            w = w[:j] + w[j + 1] + w[j] + w[j + 2:]
        else:
            w = w[:j] + w[j] + w[j:]
        words[i] = w
    return " ".join(words)


def main():
    rng = random.Random(2026)
    src = REPO / "data" / "nl_orders" / "test.jsonl"
    out = REPO / "data" / "nl_orders" / "test_noisy.jsonl"
    rows = [json.loads(line) for line in src.read_text(encoding="utf-8").splitlines() if line.strip()]
    with out.open("w", encoding="utf-8") as f:
        for r in rows:
            r = dict(r, id=r["id"].replace("t", "n"), text=perturb(r["text"], rng), source_id=r["id"])
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(out, len(rows))


if __name__ == "__main__":
    main()
