"""hov: deterministic tools for agent-driven heterogeneous OpenVINO LLM inference.

Every command prints JSON (or a markdown table where noted) and exits non-zero on failure.
With --session, results are also written into the session's current round directory and
appended to its ledger, so agents never transcribe numbers by hand.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

from hov import paths


def _print(obj) -> None:
    print(json.dumps(obj, indent=1, ensure_ascii=False, default=str))


def _ints(s: str) -> list[int]:
    return [int(x) for x in s.split(",") if x.strip()] if s else []


def _artifact_dir(args) -> Path | None:
    if not getattr(args, "session", None):
        return None
    from hov import session

    st = session.state(args.session)
    n = args.round if getattr(args, "round", None) else st["round"]
    d = session.resolve(args.session) / (f"round-{n:02d}" if n else "")
    d.mkdir(parents=True, exist_ok=True)
    return d


def _round_no(args) -> int | None:
    from hov import session

    return args.round or session.state(args.session)["round"] or None


def cmd_env(args) -> int:
    from hov import env

    _print(env.preflight(args.quiet_seconds))
    return 0


def cmd_units(args) -> int:
    from hov import units
    from hov.model import Bundle

    b = Bundle(args.model)
    rows = units.summary(b.read_lm(), b.layer_types)
    if args.json:
        _print(rows)
        return 0
    print("| unit | kind | ops | matmuls | weight MB | states |\n|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['unit']} | {r.get('kind', '')} | {r['ops']} | {r['matmuls']} | {r['weight_mb']} | {r['states']} |")
    print("\nSelectors: all, prelude, head, L3, L3.mixer, L3.mlp, L0-L11, L0-L11.mlp, mixers:linear, "
          "mixers:full, mlps")
    return 0


def cmd_plan_validate(args) -> int:
    from hov import plan as planmod
    from hov.model import Bundle

    bad = 0
    out = []
    for p in args.plans:
        try:
            pl = planmod.load(p)
            errs = planmod.validate(pl, Bundle(pl["model"]).layer_types)
            segs = planmod.segments(pl, Bundle(pl["model"]).layer_types) if pl.get("affinity") else None
        except (planmod.PlanError, FileNotFoundError, ValueError) as e:
            errs, segs = [str(e)], None
        base_names = {Path(f).stem for f in (paths.root() / "plans" / "baseline").glob("*.json")}
        if "plans/baseline/" not in str(Path(p).resolve()) and Path(p).stem in base_names:
            errs.append(f"warning: name {Path(p).stem!r} is a baseline plan's name; use rNN-<slug> for session plans")
        fatal = planmod.fatal(errs)
        bad += bool(fatal)
        out.append({"plan": p, "valid": not fatal, "problems": errs,
                    "segments": [{"device": d, "units": f"{u[0]}..{u[-1]}", "count": len(u)} for d, u in segs]
                    if segs else None})
    _print(out)
    return 1 if bad else 0


def cmd_plan_diff(args) -> int:
    from hov import plan as planmod

    a, b = planmod.load(args.a), planmod.load(args.b)
    keys = sorted((set(a) | set(b)) - {"_path"})
    changed = {k: {"a": a.get(k), "b": b.get(k)} for k in keys if a.get(k) != b.get(k)}
    meta = {"name", "notes", "parent"}
    _print({"a": args.a, "b": args.b, "changed": changed,
            "changes_besides_name_notes_parent": sorted(set(changed) - meta),
            "same_configuration": planmod.plan_hash(a) == planmod.plan_hash(b)})
    return 0


def cmd_run(args) -> int:
    from hov import plan as planmod
    from hov.engine import make_engine

    pl = planmod.load(args.plan)
    e = make_engine(pl)
    ids = e.bundle.tokenize(args.prompt)
    s = e.stream()
    t0 = time.perf_counter()
    out = s.generate(ids, args.max_new, e.bundle.eos_ids)
    dt = time.perf_counter() - t0
    _print({"plan": pl["name"], "engine": e.info(), "prompt_tokens": len(ids), "new_tokens": len(out),
            "seconds": round(dt, 3), "text": e.bundle.detokenize(out)})
    return 0


def cmd_check(args) -> int:
    from hov import check, ledger
    from hov import plan as planmod

    pl = planmod.load(args.plan)
    try:
        res = check.run_check(pl)
    except Exception as e:  # compile or run failure is a result, not a crash
        res = {"plan": pl["name"], "passed": False, "error": f"{type(e).__name__}: {e}".strip()[-2000:]}
    d = _artifact_dir(args)
    if d:
        f = d / f"check-{pl['name']}.json"
        f.write_text(json.dumps(res, indent=1))
        res["record"] = str(f)
        ledger.append(args.session, "check", plan=pl["name"], plan_hash=planmod.plan_hash(pl),
                      passed=res.get("passed"), fusion_ok=res.get("fusion_ok"), overall=res.get("overall"),
                      error=res.get("error"), evidence=str(f), round=_round_no(args))
    _print(res)
    return 0 if res.get("passed") else 1


def cmd_bench(args) -> int:
    from hov import bench, devmon, ledger
    from hov import plan as planmod
    from hov.engine import make_engine

    pl = planmod.load(args.plan)
    q = devmon.quiet(1.0)
    if not q["quiet"] and not args.no_quiet:
        _print({"error": "devices busy before measuring", "quiet": q})
        return 2
    try:
        e = make_engine(pl)
        trace_dir = None
        if args.trace:
            trace_dir = _artifact_dir(args) or paths.runs_dir() / "traces"
            Path(trace_dir).mkdir(parents=True, exist_ok=True)
        res = bench.run_bench(e, _ints(args.ttft), _ints(args.decode), repeats=args.repeats, steps=args.steps,
                              trace_dir=trace_dir)
    except Exception as ex:
        res = {"plan": pl["name"], "error": f"{type(ex).__name__}: {ex}".strip()[-2000:]}
    res["quiet_before"] = q
    d = _artifact_dir(args)
    if d:
        f = d / f"bench-{pl['name']}.json"
        f.write_text(json.dumps(res, indent=1))
        res["record"] = str(f)
        results = [r for r in res.get("ttft", []) + res.get("decode", []) if "metric" in r]
        ledger.append(args.session, "measure", plan=pl["name"], plan_hash=planmod.plan_hash(pl),
                      plan_path=args.plan, results=results, error=res.get("error"),
                      engine=res.get("engine"), evidence=str(f), round=_round_no(args))
    _print(res)
    return 1 if "error" in res else 0


def cmd_ab(args) -> int:
    from hov import ab, ledger

    d = _artifact_dir(args)
    res = ab.run_ab(args.baseline, args.candidate, args.metric, slices=args.slices, repeats=args.repeats,
                    min_gain=args.min_gain, out_dir=d or paths.runs_dir() / "ab", require_quiet=not args.no_quiet)
    if d:
        dd = res["decision"]
        ledger.append(args.session, "ab", plan=res["candidate"]["plan"], baseline=res["baseline"]["plan"],
                      metric=args.metric, action=dd["action"], guard=res["guard"]["status"], mean_gain=dd["mean_gain"],
                      interval=dd["interval"], candidate_median=dd["candidate_median"],
                      baseline_median=dd["baseline_median"], evidence=res["record"], round=_round_no(args))
    _print({k: v for k, v in res.items() if k != "slices"})
    return 0


def cmd_guard(args) -> int:
    from hov import guard

    res = guard.check(args.session)
    d = _artifact_dir(args) if args.round else None  # only the checker's --round run is evidence
    if d:
        f = d / f"guard-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}.json"  # UTC, like A/B records
        f.write_text(json.dumps(res, indent=1))
        res["record"] = str(f)
    _print(res)
    return 0 if res["ok"] else 1


def cmd_verdict(args) -> int:
    from hov import verdict

    errs = verdict.validate(args.file)
    _print({"file": args.file, "valid": not errs, "problems": errs})
    return 1 if errs else 0


def cmd_ledger(args) -> int:
    from hov import ledger, session

    if args.action == "show":
        if args.json:
            _print(ledger.table(args.session))
        else:
            print(ledger.render(args.session))
        return 0
    if args.action == "verify":
        problems = ledger.verify(args.session)
        _print({"ok": not problems, "problems": problems})
        return 1 if problems else 0
    if args.action == "mark":
        st = session.state(args.session)
        row = ledger.mark(args.session, args.plan, args.status, args.reason, args.evidence or [],
                          args.round or st["round"] or None)
        if args.incumbent:
            session.set_incumbent(args.session, args.incumbent)
        _print(row)
        return 0
    return 2


def cmd_session(args) -> int:
    from hov import ledger, session

    if args.action == "new":
        d = session.new(args.name, args.rounds, args.model, args.incumbent)
        _print({"session": str(d), "state": session.state(d)})
        return 0
    if args.action == "next":
        _print(session.next_step(args.name))
        return 0
    st = session.state(args.name)
    out = {"state": st}
    if st.get("incumbent"):
        from hov import plan as planmod

        inc = planmod.load(st["incumbent"])
        out["incumbent_plan_name"] = inc["name"]
    out["table"] = ledger.table(session.resolve(args.name))
    _print(out)
    return 0


def cmd_round(args) -> int:
    from hov import session

    d = session.new_round(args.session)
    _print({"round_dir": str(d), "state": session.state(args.session)})
    return 0


def cmd_report(args) -> int:
    from hov import report

    path = report.write(args.session)
    print(path)
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="hov", description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    def sess(p, rounds=True):
        p.add_argument("--session", help="session name (runs/<name>) or directory; record results there")
        if rounds:
            p.add_argument("--round", type=int, help="round number (default: the session's current round)")

    p = sub.add_parser("env", help="versions, devices and idle load")
    p.add_argument("--quiet-seconds", type=float, default=2.0)
    p.set_defaults(fn=cmd_env)

    p = sub.add_parser("units", help="partition units of the model (markdown table)")
    p.add_argument("--model", default=paths.default_model())
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_units)

    p = sub.add_parser("plan", help="plan tools")
    psub = p.add_subparsers(dest="action", required=True)
    pv = psub.add_parser("validate", help="check plan files and show their device segments")
    pv.add_argument("plans", nargs="+")
    pv.set_defaults(fn=cmd_plan_validate)
    pd = psub.add_parser("diff", help="key-level difference between two plans (a = incumbent, b = candidate)")
    pd.add_argument("a")
    pd.add_argument("b")
    pd.set_defaults(fn=cmd_plan_diff)

    p = sub.add_parser("run", help="generate text with a plan (smoke test)")
    p.add_argument("plan")
    p.add_argument("--prompt", default="<|im_start|>user\nWhat is the capital of France?<|im_end|>\n"
                                       "<|im_start|>assistant\n<think>\n\n</think>\n\n")
    p.add_argument("--max-new", type=int, default=32)
    p.set_defaults(fn=cmd_run)

    p = sub.add_parser("check", help="correctness vs the reference, execution devices, fusions")
    p.add_argument("plan")
    sess(p)
    p.set_defaults(fn=cmd_check)

    p = sub.add_parser("bench", help="TTFT and multi-stream decode of one plan")
    p.add_argument("plan")
    p.add_argument("--ttft", default="512,2048,8192", help="prompt lengths, comma separated")
    p.add_argument("--decode", default="1,4", help="concurrent stream counts, comma separated")
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--steps", type=int, default=32)
    p.add_argument("--no-quiet", action="store_true", help="measure even if devices are busy")
    p.add_argument("--trace", action="store_true", help="split backend: write a Chrome trace per metric")
    sess(p)
    p.set_defaults(fn=cmd_bench)

    p = sub.add_parser("ab", help="paired A/B of two plans on one metric (accept/reject/hold)")
    p.add_argument("baseline")
    p.add_argument("candidate")
    p.add_argument("--metric", required=True, help="ttft@<tokens> or decode@<streams>")
    p.add_argument("--slices", type=int, default=8, help="even; half are measured with each compile order")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--min-gain", type=float, default=0.0, help="minimum relative gain to accept")
    p.add_argument("--no-quiet", action="store_true")
    sess(p)
    p.set_defaults(fn=cmd_ab)

    p = sub.add_parser("guard", help="protected files untouched and ledger intact since the session began")
    p.add_argument("session")
    p.add_argument("--round", type=int)
    p.set_defaults(fn=cmd_guard)

    p = sub.add_parser("verdict", help="validate a checker verdict")
    vsub = p.add_subparsers(dest="action", required=True)
    vv = vsub.add_parser("validate")
    vv.add_argument("file")
    vv.set_defaults(fn=cmd_verdict)

    p = sub.add_parser("ledger", help="session ledger: show, verify, mark")
    p.add_argument("action", choices=["show", "verify", "mark"])
    p.add_argument("session")
    p.add_argument("--json", action="store_true")
    p.add_argument("--plan")
    p.add_argument("--status")
    p.add_argument("--reason")
    p.add_argument("--evidence", nargs="*")
    p.add_argument("--round", type=int)
    p.add_argument("--incumbent", help="with mark: make this plan file the session's incumbent")
    p.set_defaults(fn=cmd_ledger)

    p = sub.add_parser("session", help="start, inspect or hand over a tuning session")
    p.add_argument("action", choices=["new", "status", "next"],
                   help="next: which role acts next, why, and the handoff prompt to give it")
    p.add_argument("name")
    p.add_argument("--rounds", type=int, default=8)
    p.add_argument("--model", default=None)
    p.add_argument("--incumbent", default=None, help="starting plan file (usually the best baseline)")
    p.set_defaults(fn=cmd_session)

    p = sub.add_parser("round", help="open the next round of a session")
    p.add_argument("action", choices=["new"])
    p.add_argument("session")
    p.set_defaults(fn=cmd_round)

    p = sub.add_parser("report", help="write runs/<session>/report.md from the ledger and verdicts")
    p.add_argument("session")
    p.set_defaults(fn=cmd_report)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if getattr(args, "session", None) and args.cmd != "session":
        from hov import session

        args.session = str(session.resolve(args.session))  # every module gets the directory
    if getattr(args, "cmd", None) == "ledger" and args.action == "mark":
        missing = [k for k in ("plan", "status", "reason") if not getattr(args, k)]
        if missing:
            print(f"ledger mark needs --{', --'.join(missing)}", file=sys.stderr)
            return 2
    try:
        return args.fn(args)
    except Exception as e:  # noqa: BLE001  report as JSON so agents can read it
        _print({"error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-1500:]})
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
