"""Benchmarks of one compiled plan: time to first token and multi-stream decode throughput.

Inputs are random token ids from a fixed seed (no special tokens), so every plan sees the same
work. TTFT covers embedding, the whole prefill (all chunks) and the argmax of the last logits.
Decode runs N streams concurrently, one thread and one infer request each, after a prefill of
`ctx` tokens per stream. Every stream keeps decoding until the slowest has done `steps` steps;
throughput is all tokens finished in that window / its length, so streams on a faster device
are not held back by one on a slower device (as in serving). Device busy fractions come from
system-wide counters over each measurement window (hov/devmon.py).
"""

from __future__ import annotations

import statistics
import threading
import time

import numpy as np

from hov import devmon
from hov.split import Tracer

SEED = 1234
TOKEN_RANGE = (1000, 150000)  # ordinary text tokens; avoids control tokens


def random_ids(n: int, seed: int = SEED) -> np.ndarray:
    return np.random.default_rng(seed + n).integers(*TOKEN_RANGE, size=n, dtype=np.int64)


def _stats_ms(ns: list[int]) -> dict:
    ms = sorted(v / 1e6 for v in ns)
    q = lambda f: ms[min(len(ms) - 1, int(f * (len(ms) - 1) + 0.5))]  # noqa: E731
    med = statistics.median(ms)
    return {"median_ms": round(med, 2), "p10_ms": round(q(0.1), 2), "p90_ms": round(q(0.9), 2),
            "spread": round((ms[-1] - ms[0]) / med, 3) if med else None, "n": len(ms)}


def ttft_once(engine, ids: np.ndarray, stream=None) -> int:
    s = stream or engine.stream()
    s.reset()
    t0 = time.perf_counter_ns()
    int(np.argmax(s.prefill(ids)))
    return time.perf_counter_ns() - t0


def ttft(engine, length: int, repeats: int = 5, warmup: int = 1) -> dict:
    if engine.static_seq and length % engine.static_seq:
        return {"length": length, "skipped": f"not a multiple of static_seq={engine.static_seq}"}
    ids = random_ids(length)
    s = engine.stream()
    for _ in range(warmup):
        ttft_once(engine, ids, s)
    a = devmon.snap()
    times = [ttft_once(engine, ids, s) for _ in range(repeats)]
    util = devmon.busy(a, devmon.snap())
    st = _stats_ms(times)
    return {"metric": f"ttft@{length}", "length": length, **st,
            "prefill_tok_s": round(length / (st["median_ms"] / 1000), 1), "busy": util}


def decode(engine, streams: int, steps: int = 32, ctx: int = 256, warmup_steps: int = 4) -> dict:
    if engine.static_seq:
        return {"streams": streams, "skipped": f"static_seq={engine.static_seq} plan cannot run 1-token steps"}
    engine.reset_assignment()
    ss = [engine.stream() for _ in range(streams)]
    first = []
    for i, s in enumerate(ss):
        first.append(int(np.argmax(s.prefill(random_ids(ctx, SEED + i)))))
    step_ns: list[list[int]] = [[] for _ in ss]
    barrier = threading.Barrier(streams + 1)
    done = threading.Event()
    finished = [0]
    lock = threading.Lock()

    def worker(i: int) -> None:
        s, tok = ss[i], first[i]
        for _ in range(warmup_steps):
            tok = int(np.argmax(s.forward([tok])))
        barrier.wait()
        while not done.is_set():
            t0 = time.perf_counter_ns()
            tok = int(np.argmax(s.forward([tok])))
            step_ns[i].append(time.perf_counter_ns() - t0)
            if len(step_ns[i]) == steps:
                with lock:
                    finished[0] += 1
                    if finished[0] == streams:
                        done.set()

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(streams)]
    for t in threads:
        t.start()
    barrier.wait()
    a = devmon.snap()
    t0 = time.perf_counter()
    done.wait()
    wall = time.perf_counter() - t0
    util = devmon.busy(a, devmon.snap())
    for t in threads:
        t.join()
    # Tokens finished inside the window; a step still running at the deadline is not counted.
    tokens = sum(len(row) for row in step_ns) - (streams - 1)
    tpot = _stats_ms([v for row in step_ns for v in row])
    per_stream = [round(len(row) / (sum(row) / 1e9), 2) for row in step_ns]
    return {"metric": f"decode@{streams}", "streams": streams, "steps": steps, "ctx": ctx,
            "tok_s": round(tokens / wall, 2), "tpot_median_ms": tpot["median_ms"],
            "tpot_p90_ms": tpot["p90_ms"], "per_stream_tok_s": per_stream, "busy": util}


def parse_metric(spec: str) -> tuple[str, int]:
    """'ttft@2048' -> ('ttft', 2048); 'decode@4' -> ('decode', 4)."""
    kind, _, n = spec.partition("@")
    if kind not in ("ttft", "decode") or not n.isdigit():
        raise ValueError(f"metric {spec!r} must be ttft@<tokens> or decode@<streams>")
    return kind, int(n)


def measure(engine, spec: str, repeats: int = 3) -> float:
    """One number for A/B: median TTFT in ms (lower is better) or decode tok/s (higher is better)."""
    kind, n = parse_metric(spec)
    if kind == "ttft":
        r = ttft(engine, n, repeats=repeats, warmup=0)
        if "skipped" in r:
            raise ValueError(r["skipped"])
        return r["median_ms"]
    r = decode(engine, n, warmup_steps=2)
    if "skipped" in r:
        raise ValueError(r["skipped"])
    return r["tok_s"]


def lower_is_better(spec: str) -> bool:
    return parse_metric(spec)[0] == "ttft"


def run_bench(engine, lengths: list[int], streams: list[int], repeats: int = 5,
              steps: int = 32, trace_dir=None) -> dict:
    """With trace_dir (split backend only), one Chrome trace per metric is written there."""
    out = {"plan": engine.plan["name"], "engine": engine.info(), "ttft": [], "decode": []}
    jobs = [("ttft", n, lambda n=n: ttft(engine, n, repeats=repeats)) for n in lengths] + \
           [("decode", n, lambda n=n: decode(engine, n, steps=steps)) for n in streams]
    for kind, n, job in jobs:
        tracing = trace_dir is not None and hasattr(engine, "tracer")
        if tracing:
            engine.tracer = Tracer()
        r = job()
        if tracing:
            from pathlib import Path
            import json as _json

            f = Path(trace_dir) / f"trace-{engine.plan['name']}-{kind}{n}.json"
            f.write_text(_json.dumps(engine.tracer.dump()))
            r["trace"] = str(f)
            engine.tracer = None
        out[kind].append(r)
    return out
