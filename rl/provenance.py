"""Experiment provenance helpers (Milestone 2.2A.3).

Captures a hash of the code + model that was ACTUALLY running during a
training run, even if the Git working tree is dirty. This is deliberately
coarser than full Git history but does not rely on commits being pushed.
"""

from __future__ import annotations

import hashlib
import os
import subprocess
from pathlib import Path
from typing import Dict, List, Optional


_REPO = Path(__file__).resolve().parent.parent

# Files that define reproducible experiment behaviour. Anything outside
# these roots does not affect training/eval and is excluded from the
# source hash.
SOURCE_ROOTS = ("rl", "controllers", "scripts")
SOURCE_SUFFIXES = (".py", ".yaml", ".yml")

MJCF_PATH = _REPO / "models" / "wheel_legged.xml"


def _sha1(path: Path) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def enumerate_source_files() -> List[Path]:
    out: List[Path] = []
    for root in SOURCE_ROOTS:
        base = _REPO / root
        if not base.exists():
            continue
        for p in sorted(base.rglob("*")):
            if p.is_file() and p.suffix in SOURCE_SUFFIXES and "__pycache__" not in p.parts:
                out.append(p)
    return out


def source_hash() -> str:
    """One hash over the sorted (relative_path, file_sha1) list of every
    relevant source file. Changes when any tracked bytes change, even if
    the Git tree is dirty."""
    parts: List[str] = []
    for p in enumerate_source_files():
        rel = p.relative_to(_REPO).as_posix()
        parts.append(f"{rel}:{_sha1(p)}")
    joined = "\n".join(parts).encode()
    return hashlib.sha1(joined).hexdigest()


def mjcf_hash() -> str:
    return _sha1(MJCF_PATH)


def git_state() -> Dict[str, Optional[str]]:
    """Return git SHA, branch and dirty status (best-effort; non-Git repos
    report all None)."""
    def _run(args):
        try:
            return subprocess.check_output(args, cwd=_REPO,
                                           stderr=subprocess.DEVNULL).decode().strip()
        except Exception:
            return None
    sha = _run(["git", "rev-parse", "HEAD"])
    branch = _run(["git", "rev-parse", "--abbrev-ref", "HEAD"])
    dirty = _run(["git", "status", "--porcelain"])
    return {"git_sha": sha, "git_branch": branch,
            "git_dirty": bool(dirty) if dirty is not None else None,
            "git_dirty_summary": dirty}


def full_provenance() -> Dict[str, object]:
    """Snapshot of everything needed to identify what code+model ran."""
    gs = git_state()
    return {
        "git_sha": gs["git_sha"],
        "git_branch": gs["git_branch"],
        "git_dirty": gs["git_dirty"],
        "git_dirty_summary": gs["git_dirty_summary"],
        "source_hash": source_hash(),
        "mjcf_hash": mjcf_hash(),
        "source_file_count": len(enumerate_source_files()),
        "pipeline_revision": "milestone-2.2a.3",
    }
