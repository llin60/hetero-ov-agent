"""Compile a plan (backend "ov": one device, AUTO or HETERO) and run token streams on it.

A Stream owns one infer request, so it owns the model state (KV cache, conv and recurrent
states): N concurrent streams are N requests of one compiled model.
"""

from __future__ import annotations

import re
import time
from collections import Counter

import numpy as np
import openvino as ov

from hov import plan as planmod
from hov import graph, units
from hov.model import Bundle

# Fused kernels this model must keep; a placement that splits them falls back to slow loops.
FUSION_KEYS = {"gateddeltanet": "GatedDeltaNet", "scaleddotproductattention": "SDPA",
               "tensoriterator": "TensorIterator", "loop": "Loop"}


def fix_shapes(model: ov.Model, seq: int, hidden: int) -> None:
    """Batch 1 (and a fixed sequence length if seq > 0) for inputs and state variables.

    NPU subgraphs need static shapes. Only plans that use the NPU or `static_seq` get this:
    with the GPU THROUGHPUT hint a fixed-batch state no longer matches its initializer.
    """
    model.reshape({"inputs_embeds": ov.PartialShape([1, seq, hidden]), "attention_mask": ov.PartialShape([1, -1]),
                   "position_ids": ov.PartialShape([4, 1, seq]), "beam_idx": ov.PartialShape([1])})
    for var in model.get_variables():  # state shapes do not follow reshape; fix their batch too
        info = var.get_info()
        shape = info.data_shape
        if shape.rank.is_static and shape[0].is_dynamic:
            info.data_shape = ov.PartialShape([1] + [shape[i] for i in range(1, shape.rank.get_length())])
            var.update(info)
    model.validate_nodes_and_infer_types()


def build_model(plan: dict, bundle: Bundle) -> tuple[ov.Model, dict | None]:
    """Read, reshape and place the model. Returns the model and placement details (or None)."""
    model = bundle.read_lm()
    if "NPU" in plan["device"] or plan.get("static_seq"):
        fix_shapes(model, plan.get("static_seq") or -1, bundle.hidden_size)
    if not plan.get("affinity"):
        return model, None
    lt = bundle.layer_types
    op_unit = units.assign_units(model)
    unit_dev = planmod.unit_devices(plan, lt)
    report = graph.localize(model, op_unit, unit_dev, lt, bundle.hidden_size)
    regex_rules = [(re.compile(r["op_regex"]), r["device"]) for r in plan["affinity"].get("rules", [])
                   if "op_regex" in r]
    where = {}
    for op in model.get_ops():
        name = op.get_friendly_name()
        dev = unit_dev[op_unit.get(name, "prelude")]
        for rx, d in regex_rules:
            if rx.search(name):
                dev = d
        op.get_rt_info()["affinity"] = dev
        where[name] = dev
    return model, {"unit_device": unit_dev, "ops_per_device": dict(Counter(where.values())),
                   "localize": {"rewired": report.rewired, "rebuilt": report.rebuilt,
                                "rerooted": report.rerooted, "anchored": report.anchored, "remaining": report.remaining[:20]}}


class Engine:
    def __init__(self, plan: dict, bundle: Bundle | None = None):
        plan = planmod.normalize(plan)
        errs = planmod.fatal(planmod.validate(plan))
        if errs:
            raise planmod.PlanError("; ".join(errs))
        self.plan = plan
        self.bundle = bundle or Bundle(plan["model"])
        self.core = ov.Core()
        for dev, cfg in plan.get("device_config", {}).items():
            self.core.set_property(dev, {k: str(v) for k, v in cfg.items()})
        model, self.placement = build_model(plan, self.bundle)
        t0 = time.perf_counter()
        self.compiled = self.core.compile_model(model, plan["device"],
                                                {k: str(v) for k, v in plan.get("config", {}).items()})
        self.compile_s = time.perf_counter() - t0
        self.static_seq = plan.get("static_seq")
        self.chunk = plan.get("prefill_chunk") or self.static_seq

    def stream(self, replicas: list[int] | None = None) -> "Stream":
        return Stream(self)

    def paths(self) -> list[list[int] | None]:
        return [None]

    def reset_assignment(self) -> None:
        pass

    def info(self) -> dict:
        """Where the plan actually ran and whether the fused kernels survived."""
        rt = self.compiled.get_runtime_model()
        types = Counter(op.get_rt_info()["layerType"].astype(str) for op in rt.get_ops())
        fusion = Counter()
        for t, n in types.items():
            key = FUSION_KEYS.get(t.lower().replace("_", ""))
            if key:
                fusion[key] += n
        try:
            exec_devs = list(self.compiled.get_property("EXECUTION_DEVICES"))
        except RuntimeError:
            exec_devs = []
        out = {"execution_devices": exec_devs, "compile_s": round(self.compile_s, 2),
               "fusion": {k: fusion.get(k, 0) for k in FUSION_KEYS.values()}}
        if self.placement:
            out["ops_per_device"] = self.placement["ops_per_device"]
            out["localize"] = self.placement["localize"]
        return out


class Stream:
    def __init__(self, engine: Engine):
        self.engine = engine
        self.req = engine.compiled.create_infer_request()
        self.past = 0

    def reset(self) -> None:
        self.req.reset_state()
        self.past = 0

    def forward(self, ids) -> np.ndarray:
        """Run len(ids) tokens after the current state; return the last position's logits."""
        ids = np.asarray(ids, dtype=np.int64)
        t = len(ids)
        if self.engine.static_seq and t != self.engine.static_seq:
            raise ValueError(f"plan has static_seq={self.engine.static_seq}; got {t} tokens")
        pos = np.arange(self.past, self.past + t, dtype=np.int64)
        self.req.infer({
            "inputs_embeds": self.engine.bundle.embed(ids),
            "attention_mask": np.ones((1, self.past + t), dtype=np.int64),
            "position_ids": np.broadcast_to(pos, (4, 1, t)).copy(),
            "beam_idx": np.zeros(1, dtype=np.int32),
        })
        self.past += t
        return self.req.get_output_tensor(0).data[0, -1].copy()

    def prefill(self, ids) -> np.ndarray:
        ids = np.asarray(ids, dtype=np.int64)
        chunk = self.engine.chunk or len(ids)
        if self.engine.static_seq and len(ids) % chunk:
            raise ValueError(f"prompt length {len(ids)} is not a multiple of static_seq={chunk}")
        logits = None
        for s in range(0, len(ids), chunk):
            logits = self.forward(ids[s:s + chunk])
        return logits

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


def make_engine(plan: dict, bundle: Bundle | None = None):
    """Engine for the plan's backend: `ov` (one compiled model) or `split` (stage models)."""
    plan = planmod.normalize(plan)
    if plan.get("backend") == "split":
        errs = planmod.fatal(planmod.validate(plan))
        if errs:
            raise planmod.PlanError("; ".join(errs))
        from hov.split import SplitEngine

        return SplitEngine(plan, bundle)
    return Engine(plan, bundle)
