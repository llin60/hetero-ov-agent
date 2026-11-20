"""Map every op of the language model to a partition unit.

Units, in execution order: `prelude` (mask, rotary tables and other shared shape work),
`L{n}.mixer` (input norm + linear/full attention + first residual Add), `L{n}.mlp`
(post-attention norm + MLP + second residual Add), `head` (final norm + lm_head).

Named ops are classified by their friendly name (`...layers.{n}.linear_attn...`,
`...layers.{n}/aten::add/Add_1`, `...lm_head...`). Unnamed ops (Constant, Convert, ShapeOf,
the GatedDeltaNet Loop, ReadValue, ...) inherit the unit most of their consumers have; what is
left (Assign sinks) inherits from its producer. HETERO needs an affinity on every op, and an
unnamed op placed apart from its consumers breaks compilation ("undeclared parameters").
"""

from __future__ import annotations

import re
from collections import Counter

import openvino as ov

_LAYER = re.compile(r"layers\.(\d+)(?:\.([a-z_]+)|/aten::add/(Add(?:_1)?)$)")
_MIXER_PARTS = {"linear_attn", "self_attn", "input_layernorm"}
_MLP_PARTS = {"mlp", "post_attention_layernorm"}


def unit_of_name(name: str) -> str | None:
    m = _LAYER.search(name)
    if m:
        n, part, add = m.group(1), m.group(2), m.group(3)
        if part in _MIXER_PARTS or add == "Add":
            return f"L{n}.mixer"
        if part in _MLP_PARTS or add == "Add_1":
            return f"L{n}.mlp"
        return None
    if "lm_head" in name or "language_model.norm/" in name:
        return "head"
    if "language_model" in name:
        return "prelude"
    return None


def unit_order(num_layers: int) -> list[str]:
    out = ["prelude"]
    for n in range(num_layers):
        out += [f"L{n}.mixer", f"L{n}.mlp"]
    return out + ["head"]


def assign_units(model: ov.Model) -> dict[str, str]:
    """friendly name -> unit for every op (including Parameters, Results, Constants, sinks)."""
    nodes = list(model.get_ordered_ops())
    unit: dict[str, str] = {}
    for op in nodes:
        # Constants are named after the parameter they hold (the tied lm_head weight is
        # `...embed_tokens.weight`), not after their consumer: they always inherit.
        u = None if op.get_type_name() == "Constant" else unit_of_name(op.get_friendly_name())
        if u:
            unit[op.get_friendly_name()] = u
    # Consumers first: walk in reverse topological order so a chain of unnamed ops resolves at once.
    for _ in range(3):
        changed = False
        for op in reversed(nodes):
            name = op.get_friendly_name()
            if name in unit:
                continue
            votes = Counter(unit[c.get_node().get_friendly_name()]
                            for out in op.outputs() for c in out.get_target_inputs()
                            if c.get_node().get_friendly_name() in unit)
            if votes:
                unit[name] = _pick(votes)
                changed = True
        for op in nodes:  # sinks and other ops without consumers inherit from producers
            name = op.get_friendly_name()
            if name in unit:
                continue
            votes = Counter(unit[i.get_source_output().get_node().get_friendly_name()] for i in op.inputs()
                            if i.get_source_output().get_node().get_friendly_name() in unit)
            if votes:
                unit[name] = _pick(votes)
                changed = True
        if not changed:
            break
    for op in nodes:
        unit.setdefault(op.get_friendly_name(), "prelude")
    _pair_states(model, unit)
    return unit


def _rank(u: str) -> tuple[int, int]:
    m = re.match(r"L(\d+)\.(mixer|mlp)$", u)
    if m:
        return (0, 2 * int(m.group(1)) + (m.group(2) == "mlp"))
    return (1, 0) if u == "prelude" else (0, 10**6)  # head after every layer, prelude last resort


def _pick(votes: Counter) -> str:
    """Most votes; ties go to a layer unit over the prelude, then to the earliest unit.

    Consumer sets come back in no fixed order, so ties must not depend on iteration order: the
    beam-gathered key.0 state feeds both layer 3 and the prelude mask, and it must land in L3.
    """
    return min(votes.items(), key=lambda kv: (-kv[1], _rank(kv[0])))[0]


def _pair_states(model: ov.Model, unit: dict[str, str]) -> None:
    """ReadValue and Assign of one variable must live in the same unit (and so on one device)."""
    reads = {op.get_variable_id(): op for op in model.get_ops() if op.get_type_name() == "ReadValue"}
    for sink in model.get_sinks():
        rv = reads.get(sink.get_variable_id())
        if rv is not None:
            unit[sink.get_friendly_name()] = unit[rv.get_friendly_name()]


def summary(model: ov.Model, layer_types: list[str]) -> list[dict]:
    """One row per unit: op count, MatMul count, constant (weight) bytes, state variables."""
    units = assign_units(model)
    rows = {u: {"unit": u, "ops": 0, "matmuls": 0, "weight_mb": 0.0, "states": 0}
            for u in unit_order(len(layer_types))}
    for op in model.get_ops():
        r = rows.setdefault(units[op.get_friendly_name()], {"unit": units[op.get_friendly_name()], "ops": 0,
                                                             "matmuls": 0, "weight_mb": 0.0, "states": 0})
        t = op.get_type_name()
        r["ops"] += 1
        r["matmuls"] += t == "MatMul"
        r["states"] += t == "ReadValue"
        if t == "Constant":
            r["weight_mb"] += op.get_byte_size() / 2**20
    for r in rows.values():
        r["weight_mb"] = round(r["weight_mb"], 1)
        m = re.match(r"L(\d+)\.(\w+)", r["unit"])
        if m and m.group(2) == "mixer":
            r["kind"] = layer_types[int(m.group(1))]
    return list(rows.values())


# ---- selectors -------------------------------------------------------------------------------

_RANGE = re.compile(r"^L(\d+)(?:-L?(\d+))?(?:\.(mixer|mlp))?$")


def select(spec: str, layer_types: list[str]) -> set[str]:
    """Expand one selector into unit names.

    `all`, `prelude`, `head`, `L3` (both units of layer 3), `L3.mixer`, `L0-L11` (layers 0..11
    inclusive), `L0-L11.mlp`, `mixers:linear` / `mixers:full` (mixers of that attention type),
    `mlps` (every MLP unit).
    """
    n = len(layer_types)
    spec = spec.strip()
    if spec == "all":
        return set(unit_order(n))
    if spec in ("prelude", "head"):
        return {spec}
    if spec == "mlps":
        return {f"L{i}.mlp" for i in range(n)}
    if spec.startswith("mixers:"):
        kind = spec.split(":", 1)[1]
        want = {"linear": "linear_attention", "full": "full_attention"}.get(kind, kind)
        return {f"L{i}.mixer" for i, t in enumerate(layer_types) if t == want}
    m = _RANGE.match(spec)
    if not m:
        raise ValueError(f"unknown unit selector {spec!r}")
    a = int(m.group(1))
    b = int(m.group(2)) if m.group(2) is not None else a
    if not (0 <= a <= b < n):
        raise ValueError(f"selector {spec!r} is outside layers 0..{n - 1}")
    parts = [m.group(3)] if m.group(3) else ["mixer", "mlp"]
    return {f"L{i}.{p}" for i in range(a, b + 1) for p in parts}
