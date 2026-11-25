"""Correctness of a plan against a cached reference, plus where it ran and which fusions survived.

The reference (`ref-exact`: whole model on CPU, f32 compute and f32 KV cache) greedily decodes
`forced_tokens` tokens per prompt in assets/prompts.json and stores every position's logits.
A candidate is run teacher-forced along the reference tokens, so one early disagreement does not
cascade, and compared position by position: argmax agreement and KL(reference || candidate).
Thresholds and required fusions come from configs/check.yaml (protected).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import yaml

from hov import paths
from hov.engine import make_engine
from hov.model import Bundle

REFERENCES = {
    "ref-exact": {"schema": "plan.v1", "name": "ref-exact", "device": "CPU",
                  "device_config": {"CPU": {"INFERENCE_PRECISION_HINT": "f32", "KV_CACHE_PRECISION": "f32"}}},
    "ref-gpu": {"schema": "plan.v1", "name": "ref-gpu", "device": "GPU"},
}


def load_config() -> dict:
    return yaml.safe_load((paths.root() / "configs" / "check.yaml").read_text())


CHAT = "<|im_start|>user\n{body}\n\n{question}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def load_prompts() -> dict:
    prompts = json.loads((paths.root() / "assets" / "prompts.json").read_text())
    for p in prompts["prompts"]:
        if "file" in p:
            body = (paths.root() / "assets" / p["file"]).read_text()
            p["text"] = CHAT.format(body=body.strip(), question=p["question"])
    return prompts


def _ref_path(model_dir: str, ref: str, prompts: dict) -> Path:
    key = hashlib.sha256(json.dumps([str(Path(model_dir).resolve()), ref, prompts["prompts"],
                                     prompts["forced_tokens"]]).encode()).hexdigest()[:12]
    return paths.runs_dir() / "ref" / f"{ref}-{key}.npz"


def reference(model_dir: str, ref: str = "ref-exact", bundle: Bundle | None = None) -> dict:
    """Tokens and per-position logits of the reference plan, computed once and cached in runs/ref/."""
    prompts = load_prompts()
    path = _ref_path(model_dir, ref, prompts)
    if not path.exists():
        bundle = bundle or Bundle(model_dir)
        engine = make_engine({**REFERENCES[ref], "model": model_dir}, bundle)
        arrays = {}
        for p in prompts["prompts"]:
            ids = bundle.tokenize(p["text"])
            s = engine.stream()
            logits = [s.prefill(ids)]
            toks = []
            for _ in range(prompts["forced_tokens"]):
                toks.append(int(np.argmax(logits[-1])))
                logits.append(s.forward([toks[-1]]))
            arrays[f"{p['id']}.prompt"] = ids
            arrays[f"{p['id']}.tokens"] = np.array(toks, np.int64)
            arrays[f"{p['id']}.logits"] = np.stack(logits[:-1]).astype(np.float32)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, **arrays)
    data = np.load(path)
    return {"path": str(path), "ids": [p["id"] for p in prompts["prompts"]],
            **{k: data[k] for k in data.files}}


def _log_softmax(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float64)
    m = x.max(axis=-1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(axis=-1, keepdims=True))


def compare(ref_logits: np.ndarray, cand_logits: np.ndarray) -> dict:
    lr, lc = _log_softmax(ref_logits), _log_softmax(cand_logits)
    kl = (np.exp(lr) * (lr - lc)).sum(axis=-1)
    agree = ref_logits.argmax(-1) == cand_logits.argmax(-1)
    return {"positions": int(agree.size), "top1_agreement": float(agree.mean()), "mean_kl": float(kl.mean()),
            "max_kl": float(kl.max()), "max_abs_logit_diff": float(np.abs(ref_logits - cand_logits).max())}


def _batched_path(engine, path, refdata) -> dict:
    """Prefill each prompt alone, then teacher-force all of them as batch groups of decode_batch
    rows. Prompts differ in length, so the left-padded KV merge and per-row masks are exercised."""
    ids = refdata["ids"]
    b = engine.decode_batch
    cand = {pid: [] for pid in ids}
    for k in range(0, len(ids), b):
        group = ids[k:k + b]
        streams = []
        for pid in group:
            s = engine.stream(path)
            cand[pid].append(s.prefill(refdata[f"{pid}.prompt"]))
            streams.append(s)
        g = engine.batch(streams)
        n = len(refdata[f"{group[0]}.tokens"])
        for j in range(n - 1):
            out = g.step([int(refdata[f"{pid}.tokens"][j]) for pid in group])
            for r, pid in enumerate(group):
                cand[pid].append(out[r])
    per_prompt = {pid: compare(refdata[f"{pid}.logits"], np.stack(cand[pid])) for pid in ids}
    o = compare(np.concatenate([refdata[f"{pid}.logits"] for pid in ids]),
                np.concatenate([np.stack(cand[pid]) for pid in ids]))
    return {"replicas": path, "batched": b, "overall": o, "per_prompt": per_prompt}


def run_check(plan: dict, engine=None, ref: str | None = None) -> dict:
    cfg = load_config()
    ref = ref or cfg["reference"]
    bundle = engine.bundle if engine else Bundle(plan["model"])
    refdata = reference(plan["model"], ref, bundle)
    engine = engine or make_engine(plan, bundle)
    if engine.static_seq:
        return {"plan": plan["name"], "skipped": f"static_seq={engine.static_seq}: prompts and single-token "
                "steps have other lengths; check the matching dynamic plan instead"}
    per_path, overall = [], None
    for path in engine.paths():  # split plans: every replica of every stage is checked
        per_prompt, all_ref, all_cand = {}, [], []
        for pid in refdata["ids"]:
            s = engine.stream(path)
            logits = [s.prefill(refdata[f"{pid}.prompt"])]
            for tok in refdata[f"{pid}.tokens"][:-1]:
                logits.append(s.forward([int(tok)]))
            cand = np.stack(logits)
            per_prompt[pid] = compare(refdata[f"{pid}.logits"], cand)
            all_ref.append(refdata[f"{pid}.logits"])
            all_cand.append(cand)
        o = compare(np.concatenate(all_ref), np.concatenate(all_cand))
        per_path.append({"replicas": path, "overall": o, "per_prompt": per_prompt})
        if getattr(engine, "decode_batch", 1) > 1:  # the same prompts decoded as batch groups
            per_path.append(_batched_path(engine, path, refdata))
            o = per_path[-1]["overall"] if per_path[-1]["overall"]["top1_agreement"] < o["top1_agreement"] or \
                per_path[-1]["overall"]["mean_kl"] > o["mean_kl"] else o
        if overall is None or (o["top1_agreement"], -o["mean_kl"]) < (overall["top1_agreement"], -overall["mean_kl"]):
            overall = o  # the worst path decides
    lengths = {pid: int(len(refdata[f"{pid}.prompt"])) for pid in refdata["ids"]}
    chunk = engine.chunk
    coverage = {"prompt_tokens": lengths, "prefill_chunk": chunk,
                "max_chunks_in_one_prefill": max(-(-n // chunk) for n in lengths.values()) if chunk else 1,
                "note": "chunk boundaries are verified only when max_chunks_in_one_prefill > 1"}
    th = cfg["thresholds"]
    info = engine.info()
    fusion_ok = all(info["fusion"].get(k, 0) >= v for k, v in cfg["fusion"].items())
    correct = overall["top1_agreement"] >= th["top1_agreement_min"] and overall["mean_kl"] <= th["mean_kl_max"]
    return {"plan": plan["name"], "reference": ref, "reference_file": refdata["path"],
            "passed": bool(correct), "fusion_ok": fusion_ok, "overall": overall, "thresholds": th,
            "per_prompt": per_path[0]["per_prompt"] if len(per_path) == 1 else None,
            "per_path": per_path if len(per_path) > 1 else None, "coverage": coverage, "engine": info}
