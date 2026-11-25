# Tuning protocol: sessions, rounds and hand-offs

The loop lives in files, so any agent runtime can drive it: a person clicking Copilot handoff
buttons, Claude Code subagents, or (phase B) a custom orchestrator. Each step reads what the
previous one wrote and writes one thing back.

```
optimizer ──hypothesis.md──▶ partitioner ──plans/<name>.json──▶ executor ──check/bench records──▶ checker
    ▲                                                                                                  │
    └──────────────────────────── verdict.json (notes passed on word for word) ◀────────────────────────┘
```

## Files

```
runs/<session>/
  state.json         name, base_commit, model, budget_rounds, round, incumbent (plan file)
  env.json           hov env at session start
  ledger.jsonl       every check/bench/ab/mark, hash-chained (never edit)
  plans/<name>.json  candidate plans
  round-NN/
    hypothesis.md    optimizer: the one change, primary and guard metrics, expected effect, evidence, risk
    check-<plan>.json   executor: hov check --session
    bench-<plan>.json   executor: hov bench --session
    ab-*.json        checker: hov ab --session (incumbent vs candidate, per target metric)
    guard-<ts>.json  checker: hov guard (timestamped; cite the one you ran)
    verdict.json     checker: assets/verdict.schema.json, validated by hov verdict validate
  report.md          hov report, at the end
```

Who acts next is derivable from these files: `uv run hov session next <session>` prints the
role, the reason and the handoff prompt (use it when switching agents or runtimes).

## Round 0: the incumbent in this session

Right after `hov session new`, measure the incumbent inside the session so every later
comparison has records of its own: `uv run hov check <incumbent> --session <s>` and
`uv run hov bench <incumbent> --session <s>`. Round-0 records land in the session root
(`runs/<session>/check-<plan>.json`, `bench-<plan>.json`), not in a round directory. Then mark
it: `uv run hov ledger mark <s> --plan <name> --status baseline --reason "incumbent, round 0"
--evidence <the two records>`.

## One round

1. **Optimizer**: `uv run hov round new <session>`, then fill `round-NN/hypothesis.md`. One
   change relative to the incumbent; cite the evidence (a ledger row, a record, a wiki note).
2. **Partitioner**: write `runs/<session>/plans/rNN-<slug>.json` with `parent` set to the
   incumbent's plan name (`incumbent_plan_name` in `hov session status`); `uv run hov plan validate`
   must report it valid with no warning; `uv run hov plan diff <incumbent> <plan>` shows the change.
3. **Executor**: smoke test (`uv run hov run <plan>`), then `uv run hov check <plan> --session <s>`
   and `uv run hov bench <plan> --session <s> --ttft ... --decode ...` (add `--trace` for split
   plans). A failure is a result: report the error record; do not change the plan (that is the
   partitioner's job).
4. **Checker** (fresh context, writes only `verdict.json`):
   - `uv run hov guard <session> --round N`;
   - read the check record (correctness, fusion, execution devices);
   - for each target metric `uv run hov ab <incumbent> <candidate> --metric M --session <s>`;
   - write `verdict.json`, run `uv run hov verdict validate`, then
     `uv run hov ledger mark <s> --plan <name> --status accepted|rejected|held|invalid --reason ... --evidence <records>`
     adding `--incumbent <plan file>` when accepted.
5. Back to the optimizer, which reads the verdict notes before anything else.

## What counts as one change

One lever per round. Re-expressing the incumbent in another backend without changing its
placement, precision or settings (e.g. the whole model on one GPU as a one-stage split plan,
because `decode_batch` exists only there) is part of the change that needs it, not a second
change; the hypothesis says so and `hov plan diff` will also list `backend`, `device` and `stages`.

The primary and guard metrics are the objective's metrics; other measurements (decode@1, TPOT,
ttft@512) are context unless the objective names them.

## Decisions

Each round has one **primary metric** (what the change should improve) and **guard metrics**
(must not regress); the checker A/B-tests all of them against the incumbent. A primary metric
needs an A/B `accept`. A guard metric is judged by non-inferiority: its A/B record's
`guard.status` is `ok` when the interval rules out a loss larger than `guard_margin`
(`configs/check.yaml`, 2%), `regressed` when it rules out anything smaller, `inconclusive`
otherwise. (Identical plans differ by up to ~1% per slice, so "any significant loss" would fail
guards by chance.)

| Situation | Decision |
|---|---|
| hov guard failed | invalid |
| correctness or fusion check failed | reject |
| primary accept, every guard `ok` | accept |
| primary accept, a guard `regressed` (a trade-off) | hold: the notes describe the trade-off; the optimizer decides |
| primary accept, a guard `inconclusive` | hold: rerun that guard's A/B with more `--slices` first |
| primary hold | hold |
| primary reject | reject |

## Rules

- Round files are frozen once decided: `hov ledger mark` fingerprints `hypothesis.md` and
  `verdict.json`, and `hov guard` fails if either changes afterwards. Corrections go into the
  next round's hypothesis.
- The checker never trusts numbers it did not see in a record; `hov verdict validate` compares
  every measured value and decision with the cited A/B record.
- Accept follows the decision table above; `hov verdict validate` enforces it.
- Prefill-only plans (`static_seq`) are compared on `ttft@N` only and need a correct dynamic
  sibling plan for the correctness check.
- Stop conditions: budget used; two consecutive rounds held/rejected with nothing new learned;
  no defensible next hypothesis. Then `uv run hov report <session>` and wiki notes.
