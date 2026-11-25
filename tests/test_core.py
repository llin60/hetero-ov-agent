"""Tests that need no model or device."""

import json

import pytest

from hov import ledger, plan, units, verdict
from hov.stats import paired_decision

LT = ["linear_attention"] * 3 + ["full_attention"]
LT24 = LT * 6


def test_paired_decision_accepts_consistent_gain_and_holds_noise():
    assert paired_decision([10, 10.2, 9.9, 10.1], [9, 9.1, 8.9, 9.0]).action == "accept"
    assert paired_decision([10, 10, 10, 10], [10.5, 9.5, 10.4, 9.6]).action == "hold"
    assert paired_decision([10, 11, 10, 11], [9, 9.9, 9.1, 10], lower_is_better=False).action == "reject"


def test_selectors():
    assert units.select("L3", LT24) == {"L3.mixer", "L3.mlp"}
    assert len(units.select("L0-L11", LT24)) == 24
    assert units.select("L0-L1.mlp", LT24) == {"L0.mlp", "L1.mlp"}
    assert units.select("mixers:full", LT24) == {f"L{i}.mixer" for i in (3, 7, 11, 15, 19, 23)}
    with pytest.raises(ValueError):
        units.select("L30", LT24)


def test_unit_of_name():
    base = "__module.model.model.language_model.layers.7"
    assert units.unit_of_name(base + ".self_attn.q_proj/ov_ext::linear/MatMul") == "L7.mixer"
    assert units.unit_of_name(base + "/aten::add/Add") == "L7.mixer"
    assert units.unit_of_name(base + "/aten::add/Add_1") == "L7.mlp"
    assert units.unit_of_name(base + ".post_attention_layernorm/aten::mul/Multiply") == "L7.mlp"
    assert units.unit_of_name("__module.model.lm_head/ov_ext::linear/MatMul") == "head"
    assert units.unit_of_name("Loop_1214") is None


def _plan(**kw):
    return plan.normalize({"schema": "plan.v1", "name": "t", **kw})


def test_plan_validation():
    assert plan.fatal(plan.validate(_plan(device="GPU"), LT24)) == []
    assert plan.fatal(plan.validate(_plan(device="TPU"), LT24))
    bad_aff = _plan(device="GPU", affinity={"default": "GPU", "rules": []})
    assert any("HETERO" in e for e in plan.validate(bad_aff, LT24))
    ok = _plan(device="HETERO:GPU,CPU", affinity={"default": "GPU", "rules": [{"select": ["L12-L23", "head"],
                                                                                  "device": "CPU"}]})
    assert plan.validate(ok, LT24) == []
    assert [d for d, _ in plan.segments(ok, LT24)] == ["GPU", "CPU"]
    twice = _plan(device="HETERO:GPU,CPU", affinity={"default": "GPU", "rules": [{"select": "L12.mlp", "device": "CPU"}]})
    errs = plan.validate(twice, LT24)
    assert errs and all(e.startswith("warning:") for e in errs)


def test_prelude_follows_first_layer():
    p = _plan(device="HETERO:GPU,CPU", affinity={"default": "CPU", "rules": [{"select": "L0-L11", "device": "GPU"}]})
    assert plan.unit_devices(p, LT24)["prelude"] == "GPU"


def test_ledger_chain_detects_edits(tmp_path):
    ledger.append(tmp_path, "note", text="a")
    ledger.append(tmp_path, "measure", plan="p", results=[{"metric": "ttft@512", "median_ms": 100.0}])
    assert ledger.verify(tmp_path) == []
    lines = (tmp_path / "ledger.jsonl").read_text().splitlines()
    row = json.loads(lines[1])
    row["results"][0]["median_ms"] = 50.0
    (tmp_path / "ledger.jsonl").write_text(lines[0] + "\n" + json.dumps(row) + "\n")
    assert ledger.verify(tmp_path)


def test_round_files_frozen_after_mark(tmp_path):
    rd = tmp_path / "round-01"
    rd.mkdir()
    (rd / "hypothesis.md").write_text("h")
    (rd / "verdict.json").write_text("{}")
    ledger.mark(tmp_path, "p", "held", "r", [], 1)
    assert ledger.edited_after_mark(tmp_path) == []
    (rd / "hypothesis.md").write_text("h, cleaned up later")
    assert ledger.edited_after_mark(tmp_path) == ["round-01/hypothesis.md"]


def test_verdict_cross_checks_evidence(tmp_path):
    (tmp_path / "check.json").write_text(json.dumps({"plan": "cand", "passed": True}))
    (tmp_path / "guard.json").write_text(json.dumps({"ok": True}))
    (tmp_path / "ab.json").write_text(json.dumps({"metric": "ttft@2048", "candidate": {"plan": "cand"},
                                                  "decision": {"action": "hold", "candidate_median": 400.0}}))
    (tmp_path / "ab2.json").write_text(json.dumps({"metric": "decode@4", "candidate": {"plan": "cand"},
                                                   "decision": {"action": "reject", "candidate_median": 24.7},
                                                   "guard": {"margin": 0.02, "status": "ok"}}))
    v = {"round": 1, "candidate": "cand", "decision": "accept",
         "correctness": {"passed": True, "evidence": "check.json"}, "guard": {"ok": True, "evidence": "guard.json"},
         "measurements": [{"metric": "ttft@2048", "role": "primary", "claimed": 300, "measured": 400.0,
                           "ab_decision": "hold", "evidence": "ab.json"},
                          {"metric": "decode@4", "role": "guard", "claimed": None, "measured": 24.7,
                           "ab_decision": "reject", "evidence": "ab2.json"}], "notes": "x"}
    f = tmp_path / "verdict.json"
    f.write_text(json.dumps(v))
    assert any("primary A/B to accept" in e for e in verdict.validate(f))
    ab = json.loads((tmp_path / "ab.json").read_text())
    ab["decision"]["action"] = "accept"
    (tmp_path / "ab.json").write_text(json.dumps(ab))
    v["measurements"][0]["ab_decision"] = "accept"
    f.write_text(json.dumps(v))
    assert verdict.validate(f) == []  # a small guard loss inside the margin does not block accept
    v["measurements"][0]["ab_decision"] = "hold"
    (tmp_path / "ab.json").write_text(json.dumps({**ab, "decision": {"action": "hold", "candidate_median": 400.0}}))
    v["decision"] = "hold"
    f.write_text(json.dumps(v))
    assert verdict.validate(f) == []
    v["measurements"][0]["measured"] = 300.0
    f.write_text(json.dumps(v))
    assert any("candidate median" in e for e in verdict.validate(f))


def test_split_plan_validation():
    from hov.split import _assignment

    ok = _plan(backend="split", stages=[
        {"id": "a", "select": "L0-L11", "replicas": [{"device": "GPU"}]},
        {"id": "m", "select": "L12.mlp", "replicas": [{"device": "NPU", "static_seq": [1, 256]}]},
        {"id": "b", "select": ["L12-L23", "head"], "replicas": [{"device": "GPU"}, {"device": "CPU"}], "assign": [3, 1]}])
    errs = plan.validate(ok, LT24)
    assert any("continue the execution order" in e for e in errs)  # L12.mixer is missing before m
    ok["stages"][0]["select"] = ["L0-L11", "L12.mixer"]
    ok["stages"][2]["select"] = ["L13-L23", "head"]
    assert plan.validate(ok, LT24) == []
    bad = json.loads(json.dumps(ok))
    del bad["stages"][1]["replicas"][0]["static_seq"]
    assert any("NPU replicas need static_seq" in e for e in plan.validate(bad, LT24))
    gap = json.loads(json.dumps(ok))
    gap["stages"] = gap["stages"][:2]
    assert any("cover every unit" in e for e in plan.validate(gap, LT24))
    assert _assignment([3, 1]) == [0, 1, 0, 0] and _assignment([1, 1]) == [0, 1]


def test_session_next_walks_the_roles(tmp_path):
    from hov import session

    d = tmp_path / "s"
    (d / "plans").mkdir(parents=True)
    st = {"name": "s", "base_commit": "x", "model": "m", "budget_rounds": 1, "round": 0, "incumbent": None}
    (d / "state.json").write_text(json.dumps(st))
    nxt = lambda: session.next_step(d)  # noqa: E731
    assert nxt()["next_role"] == "optimizer" and "open round 1" in nxt()["handoff_prompt"]
    st["round"] = 1
    (d / "state.json").write_text(json.dumps(st))
    rd = d / "round-01"
    rd.mkdir()
    (rd / "hypothesis.md").write_text(session.HYPOTHESIS.format(n=1, incumbent="i", session="s"))
    assert nxt()["next_role"] == "optimizer"  # template not filled yet
    (rd / "hypothesis.md").write_text("- **Change** (one thing): decode_batch 4")
    assert nxt()["next_role"] == "partitioner"
    (d / "plans" / "r01-b4.json").write_text("{}")
    assert nxt()["next_role"] == "executor"
    (rd / "check-r01-b4.json").write_text("{}")
    (rd / "bench-r01-b4.json").write_text("{}")
    assert nxt()["next_role"] == "checker" and "write verdict.json" in nxt()["handoff_prompt"]
    (rd / "verdict.json").write_text("{}")
    assert "ledger" in nxt()["why"]
    ledger.mark(d, "r01-b4", "accepted", "r", [], 1)
    assert nxt()["next_role"] == "optimizer" and "budget" in nxt()["why"]
    (d / "closing.md").write_text("done")
    assert "report" in nxt()["why"]
    (d / "report.md").write_text("r")
    assert nxt()["next_role"] is None
