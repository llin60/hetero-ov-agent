"""Append-only experiment ledger of a tuning session: runs/<session>/ledger.jsonl.

Every row carries the hash of the previous row, so `verify` detects an edited or deleted history.
Rows are written by the tools (`hov bench --session`, `hov check --session`, `hov ab --session`,
`hov ledger mark`), never by hand. Kinds: `measure` (bench), `check`, `ab`, `mark` (a status
decision with its reason and evidence), `note`.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
from pathlib import Path

GENESIS = "0" * 16
STATUSES = ("baseline", "candidate", "accepted", "rejected", "held", "failed", "invalid")


def _hash(row: dict) -> str:
    body = {k: v for k, v in row.items() if k != "hash"}
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()[:16]


def path(session_dir: str | Path) -> Path:
    return Path(session_dir) / "ledger.jsonl"


def rows(session_dir: str | Path) -> list[dict]:
    p = path(session_dir)
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]


def append(session_dir: str | Path, kind: str, **payload) -> dict:
    existing = rows(session_dir)
    row = {"seq": len(existing), "ts": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
           "kind": kind, "prev": existing[-1]["hash"] if existing else GENESIS, **payload}
    row["hash"] = _hash(row)
    p = path(session_dir)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return row


def verify(session_dir: str | Path) -> list[str]:
    problems, prev = [], GENESIS
    for i, row in enumerate(rows(session_dir)):
        if row.get("seq") != i:
            problems.append(f"row {i}: seq is {row.get('seq')}")
        if row.get("prev") != prev:
            problems.append(f"row {i}: prev hash does not match row {i - 1}")
        if row.get("hash") != _hash(row):
            problems.append(f"row {i}: content changed after it was written")
        prev = row.get("hash")
    return problems


ROUND_FILES = ("hypothesis.md", "verdict.json")


def round_file_hashes(session_dir: str | Path, round_no: int | None) -> dict:
    if not round_no:
        return {}
    d = Path(session_dir) / f"round-{round_no:02d}"
    return {f: hashlib.sha256((d / f).read_bytes()).hexdigest()[:16] for f in ROUND_FILES if (d / f).exists()}


def mark(session_dir: str | Path, plan: str, status: str, reason: str, evidence: list[str],
         round_no: int | None = None) -> dict:
    """Record a decision; the round's hypothesis and verdict are fingerprinted so later edits show."""
    if status not in STATUSES:
        raise ValueError(f"status must be one of {STATUSES}")
    missing = [e for e in evidence if not Path(e).exists()]
    if missing:
        raise FileNotFoundError(f"evidence files do not exist: {missing}")
    return append(session_dir, "mark", plan=plan, status=status, reason=reason, evidence=evidence, round=round_no,
                  round_files=round_file_hashes(session_dir, round_no))


def edited_after_mark(session_dir: str | Path) -> list[str]:
    """Round files whose content changed after the last decision that fingerprinted them."""
    last: dict[int, dict] = {}
    for r in rows(session_dir):
        if r["kind"] == "mark" and r.get("round_files"):
            last[r["round"]] = r["round_files"]
    out = []
    for n, files in sorted(last.items()):
        now = round_file_hashes(session_dir, n)
        out += [f"round-{n:02d}/{f}" for f, h in files.items() if now.get(f) != h]
    return out


def table(session_dir: str | Path) -> list[dict]:
    """Latest status and metrics per plan name, in first-seen order."""
    out: dict[str, dict] = {}
    for r in rows(session_dir):
        name = r.get("plan")
        if not name:
            continue
        e = out.setdefault(name, {"plan": name, "status": "candidate", "metrics": {}, "ab": {}, "rounds": set()})
        if r.get("round") is not None:
            e["rounds"].add(r["round"])
        if r["kind"] == "measure":
            e["hash"] = r.get("plan_hash")
            if r.get("error"):
                e["status"] = "failed"
                e["error"] = r["error"]
            for m in r.get("results", []):
                if "metric" in m:
                    e["metrics"][m["metric"]] = m.get("median_ms", m.get("tok_s"))
        elif r["kind"] == "check":
            e["correct"] = r.get("passed")
            e["fusion_ok"] = r.get("fusion_ok")
        elif r["kind"] == "ab":
            e["ab"][r["metric"]] = f"{r['action']} {r['mean_gain'] * 100:+.1f}% vs {r['baseline']}"
        elif r["kind"] == "mark":
            e["status"] = r["status"]
            e["reason"] = r["reason"]
    for e in out.values():
        e["rounds"] = sorted(e["rounds"])
    return list(out.values())


def render(session_dir: str | Path) -> str:
    t = table(session_dir)
    metrics = sorted({m for e in t for m in e["metrics"]}, key=lambda m: (m.split("@")[0], int(m.split("@")[1])))
    head = ["plan", "status", "correct"] + [f"{m} (bench)" for m in metrics] + ["A/B vs incumbent"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for e in t:
        vals = [e["plan"], e["status"], {True: "yes", False: "NO", None: "-"}[e.get("correct")]]
        vals += [f"{e['metrics'][m]:g}" if m in e["metrics"] else "-" for m in metrics]
        vals.append("; ".join(f"{m}: {v}" for m, v in e["ab"].items()) or "-")
        lines.append("| " + " | ".join(vals) + " |")
    units = ("Bench columns are single `hov bench` medians (ttft@N: ms to first token for an N-token prompt, "
             "lower is better; decode@N: total tok/s over N concurrent streams, higher is better). They order "
             "candidates; only the A/B column (paired slices, 2 SE) supports a speedup claim.")
    return "\n".join(lines) + "\n\n" + units + "\n"
