"""Run the automated test suite and write results/tests/pytest_summary.json (used for Appendix D).

Usage: python experiments/run_tests.py
"""

from __future__ import annotations

import json
import platform
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def main() -> None:
    out = REPO / "results" / "tests"
    out.mkdir(parents=True, exist_ok=True)
    xml = out / "junit.xml"
    t0 = time.perf_counter()
    rc = subprocess.run([sys.executable, "-m", "pytest", "-q", f"--junitxml={xml}"], cwd=REPO).returncode
    seconds = time.perf_counter() - t0
    files: dict = defaultdict(lambda: {"total": 0, "passed": 0})
    for case in ET.parse(xml).getroot().iter("testcase"):
        f = case.get("classname", "").split(".")[-1] + ".py"
        files[f]["total"] += 1
        if not any(child.tag in ("failure", "error", "skipped") for child in case):
            files[f]["passed"] += 1
    passed = sum(v["passed"] for v in files.values())
    total = sum(v["total"] for v in files.values())
    summary = {"date": time.strftime("%Y-%m-%d"), "python": platform.python_version(), "passed": passed,
               "failed": total - passed, "seconds": round(seconds, 3), "files": dict(sorted(files.items()))}
    (out / "pytest_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(summary)
    sys.exit(rc)


if __name__ == "__main__":
    main()
