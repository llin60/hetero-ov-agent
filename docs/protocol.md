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
    hypothesis.md    optimizer: the one change, target metric, expected effect, evidence, risk
    check-<plan>.json   executor: hov check --session
    bench-<plan>.json   executor: hov bench --session
    ab-*.json        checker: hov ab --session (incumbent vs candidate, per target metric)
    guard.json       checker: hov guard
    verdict.json     checker: assets/verdict.schema.json, validated by hov verdict validate
  report.md          hov report, at the end
```

## One round

1. **Optimizer**: `uv run hov round new <session>`, then fill `round-NN/hypothesis.md`. One
   change relative to the incumbent; cite the evidence (a ledger row, a record, a wiki note).
2. **Partitioner**: write `runs/<session>/plans/<name>.json` with `parent` set to the incumbent's
   name; `uv run hov plan validate` must report it valid with no segment warning.
3. **Executor**: `uv run hov check <plan> --session <s>` then
   `uv run hov bench <plan> --session <s> --ttft ... --decode ...`. A failure is a result:
   report the error record; do not change the plan (that is the partitioner's job).
4. **Checker** (fresh context, writes only `verdict.json`):
   - `uv run hov guard <session> --round N`;
   - read the check record (correctness, fusion, execution devices);
   - for each target metric `uv run hov ab <incumbent> <candidate> --metric M --session <s>`;
   - write `verdict.json`, run `uv run hov verdict validate`, then
     `uv run hov ledger mark <s> --plan <name> --status accepted|rejected|held|invalid --reason ... --evidence <records>`
     adding `--incumbent <plan file>` when accepted.
5. Back to the optimizer, which reads the verdict notes before anything else.

## Rules

- The checker never trusts numbers it did not see in a record; `hov verdict validate` compares
  every measured value and decision with the cited A/B record.
- Accept = correctness passed, fusion kept, guard ok, at least one target-metric A/B accept and
  no A/B reject. Anything else is held or rejected; a failed guard makes the round invalid.
- Prefill-only plans (`static_seq`) are compared on `ttft@N` only and need a correct dynamic
  sibling plan for the correctness check.
- Stop conditions: budget used; two consecutive rounds held/rejected with nothing new learned;
  no defensible next hypothesis. Then `uv run hov report <session>` and wiki notes.
