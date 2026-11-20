"""Validate a checker verdict against assets/verdict.schema.json and against its own evidence.

Schema checks cover the subset of JSON Schema the file uses (type, enum, required,
additionalProperties, properties, items, minimum, minLength). Evidence checks: every cited file
exists; each measurement's number and A/B decision match the cited `hov ab` record; correctness
and guard flags match their records; `accept` needs a correct, guarded candidate with at least
primary A/B accept and every guard metric non-inferior within configs/check.yaml guard_margin.
"""

from __future__ import annotations

import json
from pathlib import Path

from hov import paths

_TYPES = {"object": dict, "array": list, "string": str, "integer": int, "number": (int, float),
          "boolean": bool, "null": type(None)}


def schema() -> dict:
    return json.loads((paths.root() / "assets" / "verdict.schema.json").read_text())


def _validate(value, sch: dict, where: str) -> list[str]:
    errs = []
    types = sch.get("type")
    if types:
        types = types if isinstance(types, list) else [types]
        ok = any(isinstance(value, _TYPES[t]) and not (t in ("integer", "number") and isinstance(value, bool))
                 for t in types)
        if not ok:
            return [f"{where}: expected {'/'.join(types)}"]
    if "enum" in sch and value not in sch["enum"]:
        errs.append(f"{where}: {value!r} is not one of {sch['enum']}")
    if isinstance(value, (int, float)) and "minimum" in sch and value < sch["minimum"]:
        errs.append(f"{where}: below minimum {sch['minimum']}")
    if isinstance(value, str) and len(value) < sch.get("minLength", 0):
        errs.append(f"{where}: empty")
    if isinstance(value, dict):
        for k in sch.get("required", []):
            if k not in value:
                errs.append(f"{where}: missing {k!r}")
        props = sch.get("properties", {})
        if sch.get("additionalProperties") is False:
            errs += [f"{where}: unknown key {k!r}" for k in value if k not in props]
        for k, sub in props.items():
            if k in value:
                errs += _validate(value[k], sub, f"{where}.{k}")
    if isinstance(value, list) and "items" in sch:
        for i, item in enumerate(value):
            errs += _validate(item, sch["items"], f"{where}[{i}]")
    return errs


def _load(p: str, base: Path) -> dict | None:
    for cand in (Path(p), base / p, paths.root() / p):
        if cand.exists():
            return json.loads(cand.read_text())
    return None


def validate(path: str | Path) -> list[str]:
    p = Path(path)
    v = json.loads(p.read_text())
    errs = _validate(v, schema(), "verdict")
    if errs:
        return errs
    base = p.parent
    corr = _load(v["correctness"]["evidence"], base)
    if corr is None:
        errs.append(f"correctness evidence {v['correctness']['evidence']} does not exist")
    elif bool(corr.get("passed")) is not v["correctness"]["passed"]:
        errs.append("correctness.passed disagrees with its evidence")
    elif corr.get("plan") != v["candidate"]:
        errs.append(f"correctness evidence is for plan {corr.get('plan')!r}, not {v['candidate']!r}")
    guard = _load(v["guard"]["evidence"], base)
    if guard is None:
        errs.append(f"guard evidence {v['guard']['evidence']} does not exist")
    elif bool(guard.get("ok")) is not v["guard"]["ok"]:
        errs.append("guard.ok disagrees with its evidence")
    primary, guards = [], []
    for i, m in enumerate(v["measurements"]):
        ab = _load(m["evidence"], base)
        if ab is None:
            errs.append(f"measurements[{i}]: evidence {m['evidence']} does not exist")
            continue
        if ab.get("metric") != m["metric"]:
            errs.append(f"measurements[{i}]: record is for {ab.get('metric')}, not {m['metric']}")
        if ab.get("candidate", {}).get("plan") != v["candidate"]:
            errs.append(f"measurements[{i}]: record's candidate is {ab.get('candidate', {}).get('plan')!r}")
        d = ab.get("decision", {})
        if d.get("action") != m["ab_decision"]:
            errs.append(f"measurements[{i}]: ab_decision {m['ab_decision']} but the record says {d.get('action')}")
        med = d.get("candidate_median")
        if med is not None and abs(med - m["measured"]) > 0.01 * abs(med):
            errs.append(f"measurements[{i}]: measured {m['measured']} but the record's candidate median is {med:g}")
        if m["role"] == "primary":
            primary.append(m["ab_decision"])
        else:
            status = ab.get("guard", {}).get("status")
            if status is None:
                errs.append(f"measurements[{i}]: A/B record has no guard status; rerun hov ab")
            guards.append(status)
    if not primary:
        errs.append("no measurement has role primary")
    if v["decision"] == "accept":
        if not v["correctness"]["passed"]:
            errs.append("accept with failed correctness")
        if not v["guard"]["ok"]:
            errs.append("accept with a failed guard")
        if any(a != "accept" for a in primary):
            errs.append("accept needs every primary A/B to accept")
        if any(g != "ok" for g in guards):
            errs.append("accept needs every guard metric non-inferior (A/B record guard.status ok)")
    if not v["guard"]["ok"] and v["decision"] != "invalid":
        errs.append("a failed guard makes the round invalid")
    return errs
