"""`hov ab`: interleaved paired comparison of two plans on one metric, decided by hov/stats.py.

Both plans are compiled once in this process. Slice i measures the baseline first when i is even
and the candidate first when it is odd; each side's slice value is the median of `repeats` runs.
The decision is a paired-slice 2-SE rule, so a candidate is accepted only when its per-slice gain
is consistently positive, not because two separately measured medians differ.
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

from hov import bench, devmon
from hov import plan as planmod
from hov.engine import Engine
from hov.model import Bundle
from hov.stats import paired_decision


def run_ab(baseline_path: str, candidate_path: str, metric: str, *, slices: int = 6, repeats: int = 3,
           min_gain: float = 0.0, required_se: float = 2.0, out_dir: str | Path | None = None,
           require_quiet: bool = True) -> dict:
    lower = bench.lower_is_better(metric)
    pa, pb = planmod.load(baseline_path), planmod.load(candidate_path)
    q = devmon.quiet(1.0)
    if require_quiet and not q["quiet"]:
        raise RuntimeError(f"devices busy before A/B: {q['load']}; stop the other workload or pass --no-quiet")
    bundle = Bundle(pa["model"]) if pa["model"] == pb["model"] else None
    ea = Engine(pa, bundle)
    eb = Engine(pb, bundle)
    sides = {"baseline": ea, "candidate": eb}
    for e in sides.values():  # compile caches, allocations and the first-inference cost
        bench.measure(e, metric, repeats=1)
    table = []
    for i in range(slices):
        order = ["baseline", "candidate"] if i % 2 == 0 else ["candidate", "baseline"]
        row = {"slice": i, "order": order}
        for side in order:
            row[side] = bench.measure(sides[side], metric, repeats=repeats)
        table.append(row)
    d = paired_decision([r["baseline"] for r in table], [r["candidate"] for r in table],
                        required_se=required_se, min_gain=min_gain, lower_is_better=lower)
    result = {
        "metric": metric, "unit": "ms" if lower else "tok/s", "lower_is_better": lower,
        "baseline": {"plan": pa["name"], "path": baseline_path, "hash": planmod.plan_hash(pa)},
        "candidate": {"plan": pb["name"], "path": candidate_path, "hash": planmod.plan_hash(pb)},
        "rule": "paired_slice_standard_error", "quiet_before": q, "decision": d.as_dict(), "slices": table,
    }
    ts = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = Path(out_dir) if out_dir else Path("runs") / "ab"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"ab-{pb['name']}-vs-{pa['name']}-{metric.replace('@', '')}-{ts}.json"
    out.write_text(json.dumps(result, indent=1))
    result["record"] = str(out)
    return result
