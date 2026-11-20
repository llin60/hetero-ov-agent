"""Tuning sessions and rounds on disk: the loop state that the agents hand to each other.

runs/<session>/
  state.json        name, base commit, model, round budget, current round, incumbent plan
  env.json          preflight record (versions, devices, idle load)
  ledger.jsonl      append-only results (hov/ledger.py)
  plans/            candidate plans (the partitioner writes here)
  round-NN/         hypothesis.md (optimizer), plan path, check/bench/ab/guard JSON, verdict.json (checker)
"""

from __future__ import annotations

import datetime as dt
import json
import subprocess
from pathlib import Path

from hov import env, paths

HYPOTHESIS = """# Round {n} hypothesis

- **Incumbent**: {incumbent}
- **Change** (one thing): <what differs from the incumbent plan>
- **Primary metric**: <the one metric this change should improve, e.g. decode@4>
- **Guard metrics**: <metrics that must not regress, e.g. ttft@8192, ttft@2048>
- **Expected effect**: <direction and rough size of the primary metric, and why>
- **Evidence**: <record paths, ledger rows or wiki notes the expectation rests on>
- **Ruled out**: <what earlier verdicts or rules exclude, and why this change is different>
- **Risk**: <correctness or fusion risk, compile risk>
- **Candidate plan**: runs/{session}/plans/r{n:02d}-<slug>.json
"""


def resolve(session: str | Path) -> Path:
    """A session name (runs/<name>) or a directory that holds state.json."""
    p = Path(session)
    if (p / "state.json").exists() and (p.is_absolute() or len(p.parts) > 1):
        return p.resolve()
    return paths.runs_dir() / str(session)


def state(session: str | Path) -> dict:
    return json.loads((resolve(session) / "state.json").read_text())


def _save(session: str | Path, st: dict) -> None:
    (resolve(session) / "state.json").write_text(json.dumps(st, indent=1))


def new(name: str, rounds: int = 8, model: str | None = None, incumbent: str | None = None) -> Path:
    d = paths.runs_dir() / name
    if (d / "state.json").exists():
        raise FileExistsError(f"session {name} exists at {d}")
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=paths.root(), capture_output=True, text=True)
    if head.returncode != 0:
        raise RuntimeError("the repository has no commit; commit before starting a session (guard needs a base)")
    (d / "plans").mkdir(parents=True, exist_ok=True)
    st = {"name": name, "created": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
          "base_commit": head.stdout.strip(), "model": model or paths.default_model(),
          "budget_rounds": rounds, "round": 0, "incumbent": incumbent}
    _save(d, st)
    (d / "env.json").write_text(json.dumps(env.preflight(), indent=1))
    return d


def new_round(session: str | Path) -> Path:
    st = state(session)
    if st["round"] >= st["budget_rounds"]:
        raise RuntimeError(f"round budget of {st['budget_rounds']} is used up; write the report instead")
    st["round"] += 1
    rd = resolve(session) / f"round-{st['round']:02d}"
    rd.mkdir(parents=True, exist_ok=False)
    (rd / "hypothesis.md").write_text(HYPOTHESIS.format(n=st["round"], incumbent=st.get("incumbent") or "<none>",
                                                       session=st["name"]))
    _save(session, st)
    return rd


def set_incumbent(session: str | Path, plan_path: str) -> None:
    st = state(session)
    st["incumbent"] = plan_path
    _save(session, st)


def round_dir(session: str | Path, n: int | None = None) -> Path:
    st = state(session)
    n = n or st["round"]
    return resolve(session) / f"round-{n:02d}"
