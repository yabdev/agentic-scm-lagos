import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
os.environ.setdefault("AGENTIC_SCM_LLM", "0")  # tests use the deterministic parser; the frontier model is evaluated separately
