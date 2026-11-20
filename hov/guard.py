"""`hov guard`: did a tuning session touch what it must not?

Protected paths are listed in configs/protected.txt (itself protected): the checker, benchmark,
statistics and ledger code, the correctness prompts and thresholds, the baseline plans and the
tests. Changes are taken against the session's base commit (state.json) plus untracked files.
The ledger's hash chain must also verify.
"""

from __future__ import annotations

import fnmatch
import json
import subprocess
from pathlib import Path

from hov import ledger, paths


def protected_patterns() -> list[str]:
    lines = (paths.root() / "configs" / "protected.txt").read_text().splitlines()
    return [ln.strip() for ln in lines if ln.strip() and not ln.startswith("#")]


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=paths.root(), capture_output=True, text=True, check=True).stdout


def changed_files(base: str) -> list[str]:
    files = set(_git("diff", "--name-only", base).split())
    files |= {ln[3:] for ln in _git("status", "--porcelain").splitlines() if ln.startswith("??")}
    return sorted(files)


def check(session_dir: str | Path) -> dict:
    state = json.loads((Path(session_dir) / "state.json").read_text())
    base = state["base_commit"]
    pats = protected_patterns()
    touched = [f for f in changed_files(base) if any(fnmatch.fnmatch(f, p) or f.startswith(p.rstrip("*"))
                                                    for p in pats)]
    chain = ledger.verify(session_dir)
    edited = ledger.edited_after_mark(session_dir)
    return {"ok": not touched and not chain and not edited, "base_commit": base, "protected_changed": touched,
            "ledger_problems": chain, "round_files_edited_after_decision": edited}
