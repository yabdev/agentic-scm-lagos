"""Build the public release: the archive for Zenodo and, optionally, the folder that is pushed to GitHub.

Usage: python tools/make_release.py [--out dist] [--folder path/to/agentic-scm-lagos]

The release contains only what is listed in INCLUDE: code, configuration, tests, experiment scripts, data, per-run
results, the scripts that regenerate the statistics and figures, the user guide and the Pidgin review pack. Everything
else stays private: the .env file with the API key, the thesis and journal manuscripts and the scripts that build them,
the supervisor's design files and their audit, the charter and stage records, the submission checklist, the defence
notes, the demo video, and caches.
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
VERSION = "2.1"
NAME = "agentic-scm-lagos"
INCLUDE = [  # files or folders, relative to the repository root
    "LICENSE", "README.md", "CITATION.cff", ".zenodo.json", ".gitignore", "pyproject.toml", "requirements.txt",
    "run_demo.bat", "configs", "src", "tests", "experiments", "data", "results", "tools/make_release.py",
    "docs/USER_GUIDE.md", "docs/pidgin_review", "paper/figures", "paper/make_figures.py",
    "paper/v2/analysis_v2.py", "paper/v2/figures_v2.py", "paper/v2/numbers.json",
]
EXCLUDE_DIRS = {".git", ".pytest_cache", "__pycache__", "dist", ".venv", "venv", "node_modules"}
EXCLUDE_SUFFIXES = {".pyc", ".docx", ".pdf", ".drawio", ".pptx", ".mp4"}


def keep(p: Path) -> bool:
    rel = p.relative_to(REPO)
    if any(part in EXCLUDE_DIRS or part.endswith(".egg-info") for part in rel.parts):
        return False
    if p.name.startswith(".env") or p.suffix.lower() in EXCLUDE_SUFFIXES:
        return False
    return p.is_file()


def release_files() -> list[Path]:
    out = []
    for item in INCLUDE:
        p = REPO / item
        if p.is_dir():
            out += [q for q in p.rglob("*") if keep(q)]
        elif p.is_file() and keep(p):
            out.append(p)
    return sorted(set(out))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="dist")
    ap.add_argument("--folder", help="also copy the release files into this folder (for the GitHub repository)")
    a = ap.parse_args()
    files = release_files()
    out = REPO / a.out
    out.mkdir(exist_ok=True)
    zpath = out / f"{NAME}-v{VERSION}.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for p in files:
            z.write(p, f"{NAME}-v{VERSION}/{p.relative_to(REPO).as_posix()}")
    sha = hashlib.sha256(zpath.read_bytes()).hexdigest()
    (out / f"{NAME}-v{VERSION}.sha256").write_text(f"{sha}  {zpath.name}\n")
    print(f"{len(files)} files -> {zpath} ({zpath.stat().st_size / 1e6:.1f} MB), sha256 {sha[:16]}...")
    if a.folder:
        dest = Path(a.folder)
        for p in files:
            target = dest / p.relative_to(REPO)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, target)
        print(f"copied {len(files)} files to {dest}")


if __name__ == "__main__":
    main()
