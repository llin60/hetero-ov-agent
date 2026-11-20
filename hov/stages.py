"""Cut the language model into standalone stage models for the split backend.

A stage is a contiguous run of units (`prelude`, `L{n}.mixer`, `L{n}.mlp`, `head`). For each stage
a fresh copy of the model is localized (hov/graph.py: shared shape/mask/rope work rebuilt per
stage, so only the hidden state crosses a cut), then cut: the hidden state entering the stage
becomes a Parameter `hidden_in`, the hidden state leaving it becomes the stage's Result, and the
stage keeps the ReadValue/Assign pairs of its own layers, so every stage is a stateful model
whose infer request owns that part of the KV cache and recurrent state.
"""

from __future__ import annotations

from dataclasses import dataclass

import openvino as ov
from openvino import opset13 as ops

from hov import graph, units
from hov.model import Bundle

HIDDEN_IN = "hidden_in"
HIDDEN_OUT = "hidden_out"


@dataclass
class StageModel:
    id: str
    units: list[str]
    model: ov.Model
    inputs: list[str]  # input names the stage needs, in model order
    last: bool


def stage_units(plan: dict, layer_types: list[str]) -> list[tuple[str, list[str]]]:
    """[(stage id, units in execution order)], checking the stages tile the unit order."""
    order = units.unit_order(len(layer_types))
    out, pos = [], 0
    for st in plan["stages"]:
        sels = st["select"] if isinstance(st["select"], list) else [st["select"]]
        chosen = set().union(*(units.select(s, layer_types) for s in sels))
        if st.get("include_prelude", True) and pos == 0:
            chosen.add("prelude")
        run = [u for u in order if u in chosen]
        expect = order[pos:pos + len(run)]
        if run != expect:
            raise ValueError(f"stage {st['id']}: units must continue the execution order at {order[pos]} "
                             f"without gaps (got {run[0]}..{run[-1]})")
        out.append((st["id"], run))
        pos += len(run)
    if pos != len(order):
        raise ValueError(f"stages end at {order[pos - 1]}; they must cover every unit through `head`")
    return out


def extract(plan: dict, bundle: Bundle, shape_fix=None) -> list[StageModel]:
    lt = bundle.layer_types
    plan_units = stage_units(plan, lt)
    unit_stage = {u: sid for sid, us in plan_units for u in us}
    out = []
    for i, (sid, us) in enumerate(plan_units):
        last = i == len(plan_units) - 1
        m = bundle.read_lm()
        if shape_fix:
            shape_fix(m)
        if len(plan_units) == 1:
            out.append(StageModel(sid, us, m, [p.get_friendly_name() for p in m.get_parameters()], True))
            continue
        op_unit = units.assign_units(m)
        rep = graph.localize(m, op_unit, unit_stage, lt, bundle.hidden_size)
        if rep.remaining:
            raise RuntimeError(f"stage {sid}: edges besides the hidden state still cross a cut: {rep.remaining[:3]}")

        def stage_of(node: ov.Node) -> str:
            return unit_stage[op_unit.get(node.get_friendly_name(), "prelude")]

        entering, leaving = [], set()
        for op in m.get_ops():
            for inp in op.inputs():
                src = inp.get_source_output()
                p = src.get_node()
                if p.get_type_name() == "Parameter":
                    continue
                a, b = stage_of(p), stage_of(op)
                if a == b:
                    continue
                if b == sid:
                    entering.append(inp)
                if a == sid:
                    leaving.add((p.get_friendly_name(), src.get_index()))
        sources = {(e.get_source_output().get_node().get_friendly_name(), e.get_source_output().get_index())
                   for e in entering}
        if len(sources) > 1 or len(leaving) > 1:
            raise RuntimeError(f"stage {sid}: expected one hidden tensor in and out, got {sources} / {leaving}")
        params = []
        if entering:
            src = entering[0].get_source_output()
            hp = ops.parameter(src.get_partial_shape(), src.get_element_type(), name=HIDDEN_IN)
            hp.output(0).get_tensor().set_names({HIDDEN_IN})
            for e in entering:
                e.replace_source_output(hp.output(0))
            params.append(hp)
        if last:
            results = list(m.get_results())
        else:
            (name, idx), = leaving
            node = next(op for op in m.get_ops() if op.get_friendly_name() == name)
            r = ops.result(node.output(idx))
            r.output(0).get_tensor().set_names({HIDDEN_OUT})
            results = [r]
        used = []
        for p in m.get_parameters():
            if any(stage_of(t.get_node()) == sid for t in p.output(0).get_target_inputs()):
                used.append(p)
        params = used + params
        sinks = [s for s in m.get_sinks() if stage_of(s) == sid]
        sub = ov.Model(results, sinks, params, f"stage-{sid}")
        sub.validate_nodes_and_infer_types()
        out.append(StageModel(sid, us, sub, [p.get_friendly_name() for p in params], last))
    return out
