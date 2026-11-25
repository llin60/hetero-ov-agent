"""`hov ab`: interleaved paired comparison of two plans on one metric, decided by hov/stats.py.

Devices must be idle before every slice and again right after it; a slice followed by load from
another workload (seen: a vLLM service on the same GPU shifted an A/A test by 8%) is discarded and
redone. Both plans are compiled in this process, in one order for the first half of the slices and in the
reverse order for the second half (compile order biased decode by ~0.6% in an A/A test). Slice i
measures the baseline first when i is even and the candidate first when it is odd; each side's
slice value is the median of `repeats` runs.
The decision is a paired-slice 2-SE rule, so a candidate is accepted only when its per-slice gain
is consistently positive, not because two separately measured medians differ.
"""

from __future__ import annotations

import datetime as dt
import gc
import json
import time
from pathlib import Path

from hov import bench, check, devmon
from hov import plan as planmod
from hov.engine import make_engine
from hov.model import Bundle
from hov.stats import paired_decision


MAX_RETRIES = 3       # times a slice is redone because another workload was busy right after it
QUIET_WAIT_S = 600    # longest wait for the devices to go idle before a slice


def _wait_quiet(require: bool) -> float:
    """Wait until no other workload is busy; returns seconds waited."""
    if not require:
        return 0.0
    t0 = time.monotonic()
    while not devmon.quiet(0.5)["quiet"]:
        if time.monotonic() - t0 > QUIET_WAIT_S:
            raise RuntimeError(f"devices stayed busy for {QUIET_WAIT_S} s; another workload is running")
        time.sleep(5)
    return round(time.monotonic() - t0, 1)


def run_ab(baseline_path: str, candidate_path: str, metric: str, *, slices: int = 8, repeats: int = 3,
           min_gain: float = 0.0, required_se: float = 2.0, out_dir: str | Path | None = None,
           require_quiet: bool = True) -> dict:
    lower = bench.lower_is_better(metric)
    pa, pb = planmod.load(baseline_path), planmod.load(candidate_path)
    q = devmon.quiet(1.0)
    if require_quiet and not q["quiet"]:
        raise RuntimeError(f"devices busy before A/B: {q['load']}; stop the other workload or pass --no-quiet")
    bundle = Bundle(pa["model"]) if pa["model"] == pb["model"] else None
    plans = {"baseline": pa, "candidate": pb}
    table, discarded = [], []
    # Two blocks with opposite compile order: the engine compiled second ran ~0.6% slower at
    # decode in an A/A test (identical plans), enough to flip a 2-SE decision.
    blocks = [["baseline", "candidate"], ["candidate", "baseline"]]
    for b, compile_order in enumerate(blocks):
        sides = {}
        for side in compile_order:
            sides[side] = make_engine(plans[side], bundle)
        for side in compile_order:  # compile caches, allocations and the first-inference cost
            bench.measure(sides[side], metric, repeats=1)
        for i in range(b * slices // 2, (b + 1) * slices // 2 if b == 0 else slices):
            order = ["baseline", "candidate"] if i % 2 == 0 else ["candidate", "baseline"]
            for attempt in range(MAX_RETRIES + 1):
                waited = _wait_quiet(require_quiet)
                row = {"slice": i, "order": order, "compiled_first": compile_order[0], "waited_s": waited}
                for side in order:
                    row[side] = bench.measure(sides[side], metric, repeats=repeats)
                after = devmon.quiet(0.5)
                if after["quiet"] or not require_quiet:
                    break
                discarded.append({**row, "load_after": after["load"]})  # another workload appeared
            table.append(row)
        del sides
        gc.collect()
    d = paired_decision([r["baseline"] for r in table], [r["candidate"] for r in table],
                        required_se=required_se, min_gain=min_gain, lower_is_better=lower)
    margin = float(check.load_config().get("guard_margin", 0.02))
    lo, hi = d.interval
    guard = {"margin": margin, "status": "ok" if lo > -margin else "regressed" if hi < -margin else "inconclusive",
             "meaning": "as a guard metric: ok = loss below the margin with 2 SE confidence; regressed = loss "
                        "above it; inconclusive = rerun with more slices"}
    result = {
        "metric": metric, "unit": "ms" if lower else "tok/s", "lower_is_better": lower,
        "baseline": {"plan": pa["name"], "path": baseline_path, "hash": planmod.plan_hash(pa)},
        "candidate": {"plan": pb["name"], "path": candidate_path, "hash": planmod.plan_hash(pb)},
        "rule": "paired_slice_standard_error", "quiet_before": q, "decision": d.as_dict(), "guard": guard,
        "slices": table, "discarded_slices": discarded,
    }
    ts = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = Path(out_dir) if out_dir else Path("runs") / "ab"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"ab-{pb['name']}-vs-{pa['name']}-{metric.replace('@', '')}-{ts}.json"
    out.write_text(json.dumps(result, indent=1))
    result["record"] = str(out)
    return result
