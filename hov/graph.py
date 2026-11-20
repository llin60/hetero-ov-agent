"""Make each placement segment self-contained before HETERO compilation (or stage extraction).

A segment is a maximal run of units, in execution order, placed on one device. In Qwen3.5 the
shared shape/mask/rope work is computed once and read by every later layer: the attention mask
takes past_len from ShapeOf(beam-gathered key.0 state) in layer 3, rope cos/sin come from layer 3,
and reshape targets of every linear-attention layer come from ShapeOf of a layer-0 tensor.
Across a segment boundary these become extra edges between subgraphs; HETERO fails on them
("Model references undeclared parameters ... i64[1]") and splitting them off would make every
stage depend on the first one.

`localize` rebuilds, inside the consuming segment, the producer chain of every cross-segment
edge that is cheap to recompute (shape arithmetic, mask, rope; no state, Loop, SDPA or
hidden-size activation). A ShapeOf whose input lives in another segment is pointed at the
homologous tensor of the first local layer of the same kind: the same friendly name with the
layer index replaced, or for a beam-gathered state the same-kind state of the local layer.
Dynamic dimensions (batch, sequence, past length) are equal across homologous tensors, so the
recomputed values are identical. What crosses a boundary afterwards is the hidden state and the
model inputs.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import openvino as ov
from openvino.utils.node_factory import NodeFactory

from hov import units as unitmod

HEAVY = {"ReadValue", "Assign", "Loop", "TensorIterator", "ScaledDotProductAttention", "GroupConvolution",
         "Parameter", "Result"}
_LAYER_IN_NAME = re.compile(r"layers\.(\d+)([./])")
_VAR_KIND = re.compile(r"past\.(\w+)\.(\d+)")


@dataclass
class LocalizeReport:
    rewired: int = 0
    rebuilt: int = 0
    rerooted: int = 0
    anchored: int = 0
    remaining: list[str] = field(default_factory=list)  # cross-segment edges left, besides hidden/inputs


def segments(unit_device: dict[str, str], order: list[str]) -> dict[str, int]:
    seg, s, prev = {}, 0, None
    for u in order:
        d = unit_device[u]
        if prev is not None and d != prev:
            s += 1
        seg[u], prev = s, d
    return seg


class _Localizer:
    def __init__(self, model: ov.Model, op_unit: dict[str, str], seg_of_unit: dict[str, int],
                 layer_types: list[str], hidden: int):
        self.model = model
        self.op_unit = op_unit
        self.seg_of_unit = seg_of_unit
        self.layer_types = layer_types
        self.hidden = hidden
        self.by_name = {op.get_friendly_name(): op for op in model.get_ops()}
        self.cache: dict[tuple[str, int], ov.Node] = {}
        self.cheap: dict[str, bool] = {}
        self.factories: dict[str, NodeFactory] = {}
        self.report = LocalizeReport()
        self.first_unit: dict[int, str] = {}
        for u, s in seg_of_unit.items():  # dict order is execution order
            self.first_unit.setdefault(s, u)
        self.layers_of_seg: dict[int, list[int]] = {}
        for u, s in seg_of_unit.items():
            m = re.match(r"L(\d+)\.mixer$", u)
            if m:
                self.layers_of_seg.setdefault(s, []).append(int(m.group(1)))
        self.states: dict[tuple[int, str], ov.Node] = {}  # (layer, kind) -> ReadValue
        for op in model.get_ops():
            if op.get_type_name() == "ReadValue":
                m = _VAR_KIND.search(op.get_variable_id())
                lm = re.match(r"L(\d+)\.", op_unit[op.get_friendly_name()])
                if m and lm:
                    self.states[(int(lm.group(1)), m.group(1))] = op

    def seg(self, node: ov.Node) -> int:
        return self.seg_of_unit[self.op_unit[node.get_friendly_name()]]

    def is_cheap(self, node: ov.Node) -> bool:
        """True when node's value can be recomputed from inputs, constants and ShapeOf alone."""
        name = node.get_friendly_name()
        if name in self.cheap:
            return self.cheap[name]
        t = node.get_type_name()
        if t == "Constant":
            ok = True
        elif t in HEAVY:
            ok = False
        elif t == "ShapeOf":
            ok = True  # rerooted, not recomputed
        elif any(o.get_partial_shape().rank.is_static and o.get_partial_shape().rank.get_length() > 0
                 and o.get_partial_shape()[-1].is_static and o.get_partial_shape()[-1].get_length() == self.hidden
                 for o in node.outputs()):
            ok = False  # a hidden-size activation is real work, not shape bookkeeping
        else:
            self.cheap[name] = False  # cycle guard
            ok = all(self.is_cheap(i.get_source_output().get_node()) or
                     i.get_source_output().get_node().get_type_name() == "Parameter" for i in node.inputs())
        self.cheap[name] = ok
        return ok

    def homolog(self, x: ov.Node, seg: int) -> ov.Node | None:
        """The tensor in `seg` that plays x's role: same name in a local layer of the same kind."""
        if x.get_type_name() == "Parameter":
            return x
        lm = re.match(r"L(\d+)\.", self.op_unit[x.get_friendly_name()])
        if not lm:
            return None
        n = int(lm.group(1))
        kind = self.layer_types[n]
        local = [k for k in sorted(self.layers_of_seg.get(seg, [])) if self.layer_types[k] == kind]
        for k in local:
            name = _LAYER_IN_NAME.sub(lambda m: f"layers.{k}{m.group(2)}", x.get_friendly_name())
            if name != x.get_friendly_name() and name in self.by_name:
                return self.by_name[name]
            src = x.input_value(0).get_node() if x.get_input_size() else None
            if x.get_type_name() == "Gather" and src is not None and src.get_type_name() == "ReadValue":
                vk = _VAR_KIND.search(src.get_variable_id())
                rv = self.states.get((k, vk.group(1))) if vk else None
                if rv is not None:
                    for out in rv.outputs():
                        for t in out.get_target_inputs():
                            c = t.get_node()
                            if c.get_type_name() == "Gather" and c.get_type_info() == x.get_type_info():
                                return c
        return None

    def factory(self, node: ov.Node) -> NodeFactory:
        version = node.get_type_info().version_id
        if version not in self.factories:
            self.factories[version] = NodeFactory(version)
        return self.factories[version]

    def rebuild(self, node: ov.Node, seg: int) -> ov.Node:
        if node.get_type_name() == "Parameter" or self.seg(node) == seg:
            return node
        key = (node.get_friendly_name(), seg)
        if key in self.cache:
            return self.cache[key]
        t = node.get_type_name()
        if t == "Constant":
            # A real copy: a constant folded during reshape can be freed once its consumers are
            # rewired, and a shared-memory copy would then read garbage (seen: shape 1.3e14).
            new = ov.op.Constant(node.get_tensor_view(), shared_memory=False)
        elif t == "ShapeOf":
            x = node.input_value(0)
            src = x.get_node()
            if self.seg(src) == seg or src.get_type_name() == "Parameter":
                target = src
            elif self.is_cheap(src):
                target = self.rebuild(src, seg)
            else:
                target = self.homolog(src, seg)
            if target is None:
                raise LookupError(f"no homolog of {src.get_friendly_name()} in segment {seg}")
            new = self.factory(node).create(t, [target.output(x.get_index())], node.get_attributes())
            self.report.rerooted += target is not src
        else:
            ins = [self.rebuild(i.get_source_output().get_node(), seg).output(i.get_source_output().get_index())
                   for i in node.inputs()]
            new = self.factory(node).create(t, ins, node.get_attributes())
        name = f"{node.get_friendly_name()}/hov_seg{seg}"
        new.set_friendly_name(name)
        self.op_unit[name] = self.first_unit[seg]
        self.by_name[name] = new
        self.cache[key] = new
        self.report.rebuilt += 1
        return new

    def _is_hidden(self, out: ov.Output) -> bool:
        s = out.get_partial_shape()
        return (s.rank.is_static and s.rank.get_length() == 3 and s[-1].is_static
                and s[-1].get_length() == self.hidden)

    def _reroot_input_shapes(self) -> None:
        """ShapeOf(inputs_embeds) in a later segment reads the hidden state entering that segment.

        HETERO does not declare a model input that a later subgraph reads only through ShapeOf
        ("undeclared parameters: inputs_embeds"); the entering hidden state has the same
        [batch, seq, hidden] shape.
        """
        entering: dict[int, ov.Output] = {}
        for op in self.model.get_ordered_ops():
            for i in op.inputs():
                src = i.get_source_output()
                p = src.get_node()
                if p.get_type_name() != "Parameter" and self.seg(p) != self.seg(op) and self._is_hidden(src):
                    entering.setdefault(self.seg(op), src)
        for op in list(self.model.get_ops()):
            if op.get_type_name() != "ShapeOf":
                continue
            src = op.input_value(0)
            p = src.get_node()
            if p.get_type_name() != "Parameter" or self.seg(op) not in entering or self.seg(op) == self.seg(p):
                continue
            if self._is_hidden(src):
                op.input(0).replace_source_output(entering[self.seg(op)])
                self.report.rerooted += 1
            else:
                self._anchor(op, entering[self.seg(op)])

    def _anchor(self, shape_of: ov.Node, hidden: ov.Output) -> None:
        """Add a zero that depends on `hidden` to a ShapeOf of a model input.

        Without a data dependency on its own segment, HETERO hoists the shape chain into an
        earlier subgraph of the same device, and the chain's edge into a ReadValue initializer
        becomes an undeclared Parameter. ShapeOf(hidden)[0] * 0 is not constant-foldable.
        """
        et = shape_of.get_output_element_type(0)
        batch = ov.opset13.gather(ov.opset13.shape_of(hidden, et), ov.opset13.constant([0], ov.Type.i64),
                                  ov.opset13.constant(0, ov.Type.i64))
        zero = ov.opset13.multiply(batch, ov.opset13.constant(0, et))
        targets = list(shape_of.output(0).get_target_inputs())
        anchored = ov.opset13.add(shape_of.output(0), zero)
        seg_unit = self.op_unit[shape_of.get_friendly_name()]
        for n in (batch, zero, anchored):
            n.set_friendly_name(f"{shape_of.get_friendly_name()}/hov_anchor_{n.get_type_name()}")
            self.op_unit[n.get_friendly_name()] = seg_unit
        for n in batch.input_values():
            self.op_unit[n.get_node().get_friendly_name()] = seg_unit
            for m in n.get_node().input_values():
                self.op_unit[m.get_node().get_friendly_name()] = seg_unit
        for t in targets:
            t.replace_source_output(anchored.output(0))
        self.report.anchored += 1

    def run(self) -> LocalizeReport:
        for op in list(self.model.get_ordered_ops()):
            for out in op.outputs():
                for target in list(out.get_target_inputs()):
                    c = target.get_node()
                    if op.get_type_name() == "Parameter" or self.seg(op) == self.seg(c) or not self.is_cheap(op):
                        continue
                    try:
                        new = self.rebuild(op, self.seg(c))
                    except (LookupError, RuntimeError) as e:
                        self.report.remaining.append(f"{op.get_friendly_name()} -> {c.get_friendly_name()}: {e}")
                        continue
                    target.replace_source_output(new.output(out.get_index()))
                    self.report.rewired += 1
        self._reroot_input_shapes()
        self.model.validate_nodes_and_infer_types()
        for op in self.model.get_ops():
            for i in op.inputs():
                p = i.get_source_output().get_node()
                if p.get_type_name() == "Parameter" or self.seg(p) == self.seg(op):
                    continue
                shape = i.get_source_output().get_partial_shape()
                last = shape[-1] if shape.rank.is_static and shape.rank.get_length() else None
                if not (last is not None and last.is_static and last.get_length() == self.hidden):
                    self.report.remaining.append(f"{p.get_friendly_name()} -> {op.get_friendly_name()} {shape}")
        return self.report


def localize(model: ov.Model, op_unit: dict[str, str], unit_device: dict[str, str],
             layer_types: list[str], hidden: int) -> LocalizeReport:
    """Rewire `model` in place; `op_unit` gains entries for the rebuilt nodes."""
    order = unitmod.unit_order(len(layer_types))
    seg_of_unit = segments(unit_device, order)
    return _Localizer(model, op_unit, seg_of_unit, layer_types, hidden).run()
