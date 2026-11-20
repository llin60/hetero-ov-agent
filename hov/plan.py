"""plan.v1: one compiled configuration of the language model. See docs/plan-format.md."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from hov import paths, units

BACKENDS = ("ov",)  # "split" (custom multi-model runtime) arrives with milestone A4
KEYS = {"schema", "name", "backend", "model", "device", "affinity", "config", "device_config",
        "static_seq", "prefill_chunk", "notes", "parent"}
DEVICES = ("CPU", "GPU", "NPU")


class PlanError(ValueError):
    pass


def load(path: str | Path) -> dict:
    p = Path(path)
    try:
        plan = json.loads(p.read_text())
    except json.JSONDecodeError as e:
        raise PlanError(f"{p}: not JSON: {e}") from e
    plan["_path"] = str(p)
    return normalize(plan)


def normalize(plan: dict) -> dict:
    """Fill defaults: backend "ov", the default model directory."""
    return {"backend": "ov", "model": paths.default_model(), **plan}


def plan_hash(plan: dict) -> str:
    body = {k: v for k, v in plan.items() if k in KEYS - {"name", "notes", "parent"}}
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()[:12]


def hetero_devices(device: str) -> list[str]:
    if not device.startswith("HETERO:"):
        return []
    return [d.strip().split(".")[0] for d in device.split(":", 1)[1].split(",") if d.strip()]


def validate(plan: dict, layer_types: list[str] | None = None) -> list[str]:
    """Return every problem; an empty list means the plan is valid."""
    errs = []
    unknown = set(plan) - KEYS - {"_path"}
    if unknown:
        errs.append(f"unknown keys {sorted(unknown)}")
    if plan.get("schema") != "plan.v1":
        errs.append("schema must be 'plan.v1'")
    if not re.fullmatch(r"[A-Za-z0-9_.+-]+", str(plan.get("name", ""))):
        errs.append("name is required: letters, digits, _ . + -")
    if plan.get("backend") not in BACKENDS:
        errs.append(f"backend must be one of {BACKENDS}")
    device = plan.get("device")
    if not isinstance(device, str) or not device:
        errs.append("device is required, e.g. GPU or HETERO:GPU,CPU")
        device = ""
    hdevs = hetero_devices(device)
    if device.startswith("HETERO") and not hdevs:
        errs.append("HETERO needs a device list, e.g. HETERO:GPU,CPU")
    for d in hdevs or ([device.split(".")[0]] if device and ":" not in device else []):
        if d not in DEVICES:
            errs.append(f"unknown device {d!r}")
    aff = plan.get("affinity")
    if aff is not None:
        if not hdevs:
            errs.append("affinity needs a HETERO:... device")
        if not isinstance(aff, dict) or "default" not in aff:
            errs.append("affinity must be {default: <device>, rules: [...]}")
        else:
            allowed = set(hdevs)
            if aff["default"] not in allowed:
                errs.append(f"affinity.default {aff['default']!r} is not in {sorted(allowed)}")
            for i, rule in enumerate(aff.get("rules", [])):
                if rule.get("device") not in allowed:
                    errs.append(f"affinity.rules[{i}].device {rule.get('device')!r} is not in {sorted(allowed)}")
                if ("select" in rule) == ("op_regex" in rule):
                    errs.append(f"affinity.rules[{i}] needs exactly one of select / op_regex")
                if "op_regex" in rule:
                    try:
                        re.compile(rule["op_regex"])
                    except re.error as e:
                        errs.append(f"affinity.rules[{i}].op_regex: {e}")
                if "select" in rule and layer_types is not None:
                    sels = rule["select"] if isinstance(rule["select"], list) else [rule["select"]]
                    for s in sels:
                        try:
                            units.select(s, layer_types)
                        except ValueError as e:
                            errs.append(f"affinity.rules[{i}]: {e}")
    for key in ("config",):
        if key in plan and not isinstance(plan[key], dict):
            errs.append(f"{key} must be an object")
    dc = plan.get("device_config", {})
    if not isinstance(dc, dict) or any(k not in DEVICES or not isinstance(v, dict) for k, v in dc.items()):
        errs.append("device_config must be {CPU|GPU|NPU: {property: value}}")
    for key in ("static_seq", "prefill_chunk"):
        v = plan.get(key)
        if v is not None and (not isinstance(v, int) or v <= 0):
            errs.append(f"{key} must be a positive integer or null")
    if plan.get("static_seq") and plan.get("prefill_chunk") not in (None, plan["static_seq"]):
        errs.append("with static_seq, prefill_chunk must be null or equal to static_seq")
    if aff is not None and layer_types is not None and not errs:
        devs = [d for d, _ in segments(plan, layer_types)]
        twice = sorted({d for d in devs if devs.count(d) > 1})
        if twice:
            errs.append(f"warning: {twice} appear in more than one segment ({' -> '.join(devs)}); HETERO fails to "
                        "compile such placements of this model (wiki/pitfalls/hetero-one-segment-per-device.md)")
    if "NPU" in (hdevs or [device]) and not plan.get("static_seq"):
        errs.append("warning: NPU subgraphs usually need static shapes; set static_seq (prefill-only plan)")
    return errs


def fatal(errs: list[str]) -> list[str]:
    return [e for e in errs if not e.startswith("warning:")]


def segments(plan: dict, layer_types: list[str]) -> list[tuple[str, list[str]]]:
    """[(device, [units...]), ...]: maximal runs of units on one device, in execution order."""
    unit_dev = unit_devices(plan, layer_types)
    out: list[tuple[str, list[str]]] = []
    for u in units.unit_order(len(layer_types)):
        if out and out[-1][0] == unit_dev[u]:
            out[-1][1].append(u)
        else:
            out.append((unit_dev[u], [u]))
    return out


def unit_devices(plan: dict, layer_types: list[str]) -> dict[str, str]:
    """unit -> device from the plan's affinity rules (later rules win)."""
    aff = plan["affinity"]
    unit_dev = {u: aff["default"] for u in units.unit_order(len(layer_types))}
    named_prelude = False
    for rule in aff.get("rules", []):
        if "select" in rule:
            sels = rule["select"] if isinstance(rule["select"], list) else [rule["select"]]
            named_prelude |= "prelude" in sels
            for s in sels:
                for u in units.select(s, layer_types):
                    unit_dev[u] = rule["device"]
    if not named_prelude:  # shared shape work follows the first layer unless a rule names it
        unit_dev["prelude"] = unit_dev["L0.mixer"]
    return unit_dev
