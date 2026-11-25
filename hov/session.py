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
import re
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


def _step(role: str, skill: str, why: str, session: str, instruction: str) -> dict:
    return {"next_role": role, "skill": skill, "why": why,
            "handoff_prompt": f"Session `{session}`: {instruction} Follow `skills/{skill}/SKILL.md`."}


def next_step(session: str | Path) -> dict:
    """Which role acts next and with what prompt, read only from the files on disk."""
    from hov import ledger

    d = resolve(session)
    st = state(session)
    name, n = st["name"], st["round"]
    out = {"session": name, "round": n, "budget_rounds": st["budget_rounds"], "incumbent": st.get("incumbent")}
    rows = ledger.rows(d)
    marked_rounds = {r.get("round") for r in rows if r["kind"] == "mark"}
    if st.get("incumbent") and n == 0:
        stem = None
        try:
            from hov import plan as planmod

            stem = planmod.load(st["incumbent"])["name"]
        except (OSError, ValueError):
            pass
        if stem and not ((d / f"check-{stem}.json").exists() and (d / f"bench-{stem}.json").exists()):
            return out | _step("optimizer", "ov-hetero-preflight", "the incumbent has no round-0 records in this "
                               "session", name, "measure the incumbent (preflight step 4, round 0), then open round 1.")
    if n == 0:
        return out | _step("optimizer", "ov-hetero-optimize", "no round has been opened", name,
                           "read the state and evidence, open round 1 and write its hypothesis.")
    rd = d / f"round-{n:02d}"
    hyp = rd / "hypothesis.md"
    if not hyp.exists() or "<what differs from the incumbent plan>" in hyp.read_text():
        return out | _step("optimizer", "ov-hetero-optimize", f"round {n} has no filled hypothesis", name,
                           f"write round-{n:02d}/hypothesis.md (one change, primary and guard metrics, evidence).")
    plans = set((d / "plans").glob(f"r{n:02d}-*.json"))
    plans |= {d / "plans" / f"{c.stem[len('check-'):]}.json" for c in rd.glob("check-*.json")}
    m = re.search(r"Candidate plan\*\*:\s*`?([^`\s]+\.json)", hyp.read_text())
    if m and (paths.root() / m.group(1)).exists():
        plans.add(paths.root() / m.group(1))
    plans = sorted(p for p in plans if p.exists())
    if not plans:
        return out | _step("partitioner", "ov-hetero-partition", f"round {n} has a hypothesis but no plan "
                           f"plans/r{n:02d}-*.json", name, f"write the plan that round-{n:02d}/hypothesis.md describes.")
    plan_names = [p.stem for p in plans]
    out["plans"] = [str(p) for p in plans]
    recorded = [p for p in plan_names if (rd / f"check-{p}.json").exists() and (rd / f"bench-{p}.json").exists()]
    if not recorded:
        return out | _step("executor", "ov-hetero-execute", f"round {n} plan {plan_names[-1]} has no check and bench "
                           "records", name, f"smoke-test, check and bench plans/{plan_names[-1]}.json for round {n}.")
    if not (rd / "verdict.json").exists():
        return out | _step("checker", "ov-hetero-check", f"round {n} has records but no verdict", name,
                           f"verify round {n} from the files on disk (guard, check record, A/B per metric) and "
                           "write verdict.json.")
    if n not in marked_rounds:
        return out | _step("checker", "ov-hetero-check", f"round {n} has a verdict but no ledger decision", name,
                           f"validate round-{n:02d}/verdict.json and record its decision with hov ledger mark.")
    if n >= st["budget_rounds"] or (d / "closing.md").exists():
        if not (d / "closing.md").exists():
            return out | _step("optimizer", "ov-hetero-optimize", "the round budget is used", name,
                               "write closing.md (stop reason, final vs starting incumbent, lessons) and run hov report.")
        if not (d / "report.md").exists() or (d / "report.md").stat().st_mtime < (d / "closing.md").stat().st_mtime:
            return out | _step("optimizer", "ov-hetero-optimize", "closing notes are newer than the report", name,
                               "run `uv run hov report` to include the closing notes.")
        return out | {"next_role": None, "skill": None, "why": "the session is closed (closing notes and report "
                      "written)", "handoff_prompt": None}
    return out | _step("optimizer", "ov-hetero-optimize", f"round {n} is decided", name,
                       f"read round-{n:02d}/verdict.json, then open round {n + 1} or stop and write closing.md.")
