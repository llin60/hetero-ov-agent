"""Split backend: per-stage compiled models, replicas, stream pinning and pipelined prefill.

A plan's `stages` tile the units in order. Each stage is compiled once per replica (a device,
optionally with its own compile properties). A stream is pinned to one replica per stage for
its lifetime, because the infer request holds that stage's state; streams are spread over the
replicas by the stage's `assign` weights. Different streams run concurrently (one thread each,
OpenVINO releases the GIL during inference), so replicas on different devices serve streams in
parallel. Within one stream, decode steps run the stages in sequence; a chunked prefill runs as a
pipeline when the plan sets `pipeline: true`: stage s works on chunk k+1 while stage s+1 works on
chunk k (each stage still sees its own chunks in order, so state stays correct).
"""

from __future__ import annotations

import itertools
import queue
import threading
import time
from collections import Counter

import numpy as np
import openvino as ov

from hov import stages as stagemod
from hov.engine import FUSION_KEYS, fix_shapes
from hov.model import Bundle


class Tracer:
    """Chrome-trace events (chrome://tracing, ui.perfetto.dev): one track per stage replica."""

    def __init__(self) -> None:
        self.events: list[dict] = []
        self.t0 = time.perf_counter_ns()
        self.lock = threading.Lock()

    def add(self, name: str, track: str, stream: int, start_ns: int, end_ns: int, **args) -> None:
        with self.lock:
            self.events.append({"name": name, "ph": "X", "pid": track, "tid": f"stream {stream}",
                                "ts": (start_ns - self.t0) / 1000, "dur": (end_ns - start_ns) / 1000,
                                "args": args})

    def dump(self) -> dict:
        return {"traceEvents": self.events, "displayTimeUnit": "ms"}


def _static_variant(sm, t: int, hidden: int) -> ov.Model:
    """A copy of a stateless stage with hidden_in fixed to [1, t, hidden] (rows are padded to t)."""
    if sm.model.get_sinks():
        raise ValueError(f"stage {sm.id}: static_seq variants need a stateless stage (MLP units only); "
                         f"{sm.units[0]}..{sm.units[-1]} holds state")
    if any(p.get_friendly_name() != stagemod.HIDDEN_IN for p in sm.model.get_parameters()):
        raise ValueError(f"stage {sm.id}: static_seq variants need a stage whose only input is the hidden state")
    m = sm.model.clone()
    m.reshape({stagemod.HIDDEN_IN: ov.PartialShape([1, t, hidden])})
    return m


def _assignment(weights: list[int]) -> list[int]:
    """Weighted round robin: [3, 1] -> replica sequence 0, 0, 0, 1 repeated (interleaved)."""
    seq = []
    left = list(weights)
    while any(left):
        for r, w in enumerate(left):
            if w:
                seq.append(r)
                left[r] -= 1
    return seq


class SplitEngine:
    def __init__(self, plan: dict, bundle: Bundle | None = None):
        self.plan = plan
        self.bundle = bundle or Bundle(plan["model"])
        self.core = ov.Core()
        for dev, cfg in plan.get("device_config", {}).items():
            self.core.set_property(dev, {k: str(v) for k, v in cfg.items()})
        needs_static = any(r["device"] == "NPU" for st in plan["stages"] for r in st["replicas"])
        shape_fix = (lambda m: fix_shapes(m, -1, self.bundle.hidden_size)) if needs_static else None
        t0 = time.perf_counter()
        self.stage_models = stagemod.extract(plan, self.bundle, shape_fix)
        self.compiled: list[list] = []  # per stage, per replica: CompiledModel or {T: CompiledModel}
        for st, sm in zip(plan["stages"], self.stage_models):
            reps = []
            for r in st["replicas"]:
                cfg = {k: str(v) for k, v in {**plan.get("config", {}), **r.get("config", {})}.items()}
                if r.get("static_seq"):
                    reps.append({t: self.core.compile_model(_static_variant(sm, t, self.bundle.hidden_size),
                                                            r["device"], cfg) for t in sorted(r["static_seq"])})
                else:
                    reps.append(self.core.compile_model(sm.model, r["device"], cfg))
            self.compiled.append(reps)
        self.compile_s = time.perf_counter() - t0
        self.static_seq = None
        self.chunk = plan.get("prefill_chunk")
        self.pipeline = bool(plan.get("pipeline"))
        self.decode_batch = int(plan.get("decode_batch") or 1)
        self.cycles = [itertools.cycle(_assignment(st.get("assign") or [1] * len(st["replicas"])))
                       for st in plan["stages"]]
        self.lock = threading.Lock()
        self.pool: dict[tuple[int, int, int], list] = {}  # (stage, replica, T) -> idle stateless requests
        self.n_streams = 0
        self.tracer: Tracer | None = None

    def borrow(self, s: int, r: int) -> dict:
        """Requests for each static variant of a stateless replica, reused across streams.

        Destroying an NPU infer request broke every request created after it ("driver is not
        initialized", OpenVINO 2026.3, NPU driver 1.28), so these are pooled, never freed.
        """
        with self.lock:
            out = {}
            for t, cm in self.compiled[s][r].items():
                idle = self.pool.setdefault((s, r, t), [])
                out[t] = idle.pop() if idle else cm.create_infer_request()
            return out

    def give_back(self, s: int, r: int, reqs: dict) -> None:
        with self.lock:
            for t, req in reqs.items():
                self.pool.setdefault((s, r, t), []).append(req)

    def reset_assignment(self) -> None:
        """Restart the weighted round robin, so each measurement assigns streams the same way."""
        self.cycles = [itertools.cycle(_assignment(st.get("assign") or [1] * len(st["replicas"])))
                       for st in self.plan["stages"]]

    def stream(self, replicas: list[int] | None = None) -> "SplitStream":
        with self.lock:
            sid = self.n_streams
            self.n_streams += 1
            if replicas is None:
                replicas = [next(c) for c in self.cycles]
        return SplitStream(self, sid, replicas)

    def batch(self, members: list["SplitStream"]) -> "BatchGroup":
        return BatchGroup(self, members)

    def paths(self) -> list[list[int]]:
        """Replica choices that together exercise every replica of every stage (for checks)."""
        width = max(len(r) for r in self.compiled)
        return [[min(i, len(r) - 1) for r in self.compiled] for i in range(width)]

    def info(self) -> dict:
        per_stage, fusion = [], Counter()
        exec_devs = []
        for st, sm, reps in zip(self.plan["stages"], self.stage_models, self.compiled):
            rep_info = []
            stage_min: dict[str, int] | None = None
            for r, cm in zip(st["replicas"], reps):
                cm = next(iter(cm.values())) if isinstance(cm, dict) else cm
                rt = cm.get_runtime_model()
                types = Counter(op.get_rt_info()["layerType"].astype(str) for op in rt.get_ops())
                f = Counter()
                for t, n in types.items():
                    key = FUSION_KEYS.get(t.lower().replace("_", ""))
                    if key:
                        f[key] += n
                fd = {k: f.get(k, 0) for k in FUSION_KEYS.values()}
                devs = cm.get_property("EXECUTION_DEVICES")
                devs = [devs] if isinstance(devs, str) else list(devs)
                exec_devs += devs
                rep_info.append({"device": r["device"], "execution_devices": devs, "fusion": fd})
                stage_min = fd if stage_min is None else {
                    k: (min(stage_min[k], v) if k in ("GatedDeltaNet", "SDPA") else max(stage_min[k], v))
                    for k, v in fd.items()}
            fusion.update(stage_min)
            per_stage.append({"id": sm.id, "units": f"{sm.units[0]}..{sm.units[-1]}", "replicas": rep_info})
        return {"backend": "split", "execution_devices": sorted(set(exec_devs)), "compile_s": round(self.compile_s, 2),
                "fusion": {k: fusion.get(k, 0) for k in FUSION_KEYS.values()}, "stages": per_stage,
                "pipeline": self.pipeline, "prefill_chunk": self.chunk, "decode_batch": self.decode_batch}


class SplitStream:
    def __init__(self, engine: SplitEngine, sid: int, replicas: list[int]):
        self.engine = engine
        self.id = sid
        self.replicas = replicas
        self.reqs = []
        for s, r in enumerate(replicas):
            c = engine.compiled[s][r]
            self.reqs.append(engine.borrow(s, r) if isinstance(c, dict) else c.create_infer_request())
        self.names = [sm.inputs for sm in engine.stage_models]
        self.tracks = [f"{engine.plan['stages'][s]['id']}/{engine.plan['stages'][s]['replicas'][r]['device']}#{r}"
                       for s, r in enumerate(replicas)]
        self.past = 0

    def __del__(self) -> None:
        for s, (r, req) in enumerate(zip(self.replicas, getattr(self, "reqs", []))):
            if isinstance(req, dict):
                self.engine.give_back(s, r, req)

    def reset(self) -> None:
        for r in self.reqs:
            if not isinstance(r, dict):  # static variants are stateless
                r.reset_state()
        self.past = 0

    def _inputs(self, ids: np.ndarray, past: int) -> dict:
        t = len(ids)
        pos = np.arange(past, past + t, dtype=np.int64)
        return {"inputs_embeds": self.engine.bundle.embed(ids),
                "attention_mask": np.ones((1, past + t), dtype=np.int64),
                "position_ids": np.broadcast_to(pos, (4, 1, t)).copy(),
                "beam_idx": np.zeros(1, dtype=np.int32)}

    def _run_stage(self, s: int, feed: dict, hidden: np.ndarray | None, chunk: int) -> np.ndarray:
        inp = {k: v for k, v in feed.items() if k in self.names[s]}
        req, rows, shape = self.reqs[s], None, None
        if isinstance(req, dict):  # static variants: smallest T that fits, rows padded with zeros
            shape = hidden.shape  # [B, T, H]: per-token stage, so batch rows become tokens
            hidden = hidden.reshape(1, shape[0] * shape[1], shape[2])
            rows = hidden.shape[1]
            fits = [t for t in req if t >= rows]
            if not fits:
                raise ValueError(f"{self.tracks[s]}: {rows} tokens exceed static variants {sorted(req)}; "
                                 "set prefill_chunk (or decode_batch) to fit one of them")
            t = min(fits)
            req = req[t]
            if t > rows:
                hidden = np.concatenate([hidden, np.zeros((1, t - rows, hidden.shape[2]), hidden.dtype)], axis=1)
        if hidden is not None:
            inp[stagemod.HIDDEN_IN] = hidden
        t0 = time.perf_counter_ns()
        req.infer(inp)
        t1 = time.perf_counter_ns()
        tr = self.engine.tracer
        if tr is not None:
            tr.add(f"chunk {chunk}" if chunk >= 0 else "step", self.tracks[s], self.id, t0, t1,
                   tokens=int(feed["position_ids"].shape[-1]))
        out = req.get_output_tensor(0).data
        if rows is None:
            return out.copy()
        return out[:, :rows].reshape(shape[0], shape[1], -1).copy()

    def forward(self, ids, chunk: int = -1) -> np.ndarray:
        ids = np.asarray(ids, dtype=np.int64)
        feed = self._inputs(ids, self.past)
        h = None
        for s in range(len(self.reqs)):
            h = self._run_stage(s, feed, h, chunk)
        self.past += len(ids)
        return h[0, -1]

    def prefill(self, ids) -> np.ndarray:
        ids = np.asarray(ids, dtype=np.int64)
        chunk = self.engine.chunk or len(ids)
        bounds = [(a, min(a + chunk, len(ids))) for a in range(0, len(ids), chunk)]
        if not (self.engine.pipeline and len(bounds) > 1 and len(self.reqs) > 1):
            logits = None
            for k, (a, b) in enumerate(bounds):
                logits = self.forward(ids[a:b], chunk=k)
            return logits
        return self._pipelined(ids, bounds)

    def _pipelined(self, ids: np.ndarray, bounds: list[tuple[int, int]]) -> np.ndarray:
        n = len(self.reqs)
        qs = [queue.Queue() for _ in range(n + 1)]
        errors: list[BaseException] = []
        base = self.past

        def worker(s: int) -> None:
            while True:
                item = qs[s].get()
                if item is None:
                    qs[s + 1].put(None)
                    return
                k, feed, h = item
                try:
                    qs[s + 1].put((k, feed, self._run_stage(s, feed, h, k)))
                except BaseException as e:  # noqa: BLE001  surface in the caller
                    errors.append(e)
                    qs[s + 1].put(None)
                    return

        threads = [threading.Thread(target=worker, args=(s,), daemon=True) for s in range(n)]
        for t in threads:
            t.start()
        for k, (a, b) in enumerate(bounds):
            qs[0].put((k, self._inputs(ids[a:b], base + a), None))
        qs[0].put(None)
        last = None
        while (item := qs[n].get()) is not None:
            last = item[2]
        for t in threads:
            t.join()
        if errors:
            raise errors[0]
        self.past = base + len(ids)
        return last[0, -1]

    def generate(self, ids, max_new: int, eos: set[int] | None = None) -> list[int]:
        logits = self.prefill(ids)
        out = []
        for _ in range(max_new):
            tok = int(np.argmax(logits))
            out.append(tok)
            if eos and tok in eos:
                break
            logits = self.forward([tok])
        return out


class BatchGroup(SplitStream):
    """Several prefilled streams decoding together: one request per stage with B rows.

    Each member's state is copied into the batch request: states are concatenated on the batch
    axis, and a state with a sequence axis (the full-attention KV caches) is left-padded with
    zeros to the longest member; the per-row attention mask hides the padding. Recurrent and
    convolution states have no sequence axis. Members must share their replicas and are not used
    afterwards. A decode step then reads every weight once for B tokens.
    """

    def __init__(self, engine: SplitEngine, members: list[SplitStream]):
        if len({tuple(m.replicas) for m in members}) != 1:
            raise ValueError("batch members must be pinned to the same replicas")
        with engine.lock:
            gid = engine.n_streams
            engine.n_streams += 1
        super().__init__(engine, gid, members[0].replicas)
        self.lens = [m.past for m in members]
        self.lmax = max(self.lens)
        self.steps = 0
        b = len(members)
        for s, req in enumerate(self.reqs):
            if isinstance(req, dict):
                continue
            if engine.plan["stages"][s]["replicas"][self.replicas[s]]["device"] == "GPU":
                self._prime(s, b)
            mine = {st.name: st for st in req.query_state()}
            theirs = [{st.name: st.state.data for st in m.reqs[s].query_state()} for m in members]
            for name, st in mine.items():
                st.state = ov.Tensor(_stack_left_padded([t[name] for t in theirs]))

    def _prime(self, s: int, b: int) -> None:
        """Run the stage once on B x L_max zeros before its states are set.

        The GPU plugin ignores a KV cache set with set_state unless the request has already run a
        sequence of that length: without this the batched logits were wrong even for one stream;
        with it they match exactly (OpenVINO 2026.3). The states are overwritten right after.
        """
        t, h = self.lmax, self.engine.bundle.hidden_size
        feed = {"inputs_embeds": np.zeros((b, t, h), np.float32), "attention_mask": np.ones((b, t), np.int64),
                "position_ids": np.broadcast_to(np.arange(t, dtype=np.int64), (4, b, t)).copy(),
                "beam_idx": np.arange(b, dtype=np.int32)}
        inp = {k: v for k, v in feed.items() if k in self.names[s]}
        if stagemod.HIDDEN_IN in self.names[s]:
            inp[stagemod.HIDDEN_IN] = np.zeros((b, t, h), np.float32)
        self.reqs[s].infer(inp)

    def __len__(self) -> int:
        return len(self.lens)

    def step(self, tokens) -> np.ndarray:
        """One token per row; returns logits [B, vocab]."""
        b = len(self.lens)
        total = self.lmax + self.steps + 1
        mask = np.ones((b, total), dtype=np.int64)
        for i, n in enumerate(self.lens):
            mask[i, :self.lmax - n] = 0
        pos = np.array([n + self.steps for n in self.lens], dtype=np.int64)
        feed = {"inputs_embeds": self.engine.bundle.embed(np.asarray(tokens, dtype=np.int64)).reshape(b, 1, -1),
                "attention_mask": mask,
                "position_ids": np.broadcast_to(pos[None, :, None], (4, b, 1)).copy(),
                "beam_idx": np.arange(b, dtype=np.int32)}
        h = None
        for s in range(len(self.reqs)):
            h = self._run_stage(s, feed, h, -1)
        self.steps += 1
        return h[:, -1]


def _stack_left_padded(parts: list[np.ndarray]) -> np.ndarray:
    """Concatenate [1, ...] states on axis 0; left-pad the one axis whose length differs."""
    shapes = [p.shape for p in parts]
    differ = [ax for ax in range(1, len(shapes[0])) if len({s[ax] for s in shapes}) > 1]
    if len(differ) > 1:
        raise ValueError(f"states differ on several axes: {shapes}")
    if differ:
        ax = differ[0]
        longest = max(s[ax] for s in shapes)
        padded = []
        for p in parts:
            widths = [(0, 0)] * p.ndim
            widths[ax] = (longest - p.shape[ax], 0)
            padded.append(np.pad(p, widths))
        parts = padded
    return np.concatenate(parts, axis=0)
